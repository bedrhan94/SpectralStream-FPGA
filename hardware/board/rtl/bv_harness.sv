// bv_harness.sv - physical board-validation harness around one frozen m4g pack (m4_pack.sv, unmodified).
//
// One clock domain (the IOPLL core clock, 250 MHz on the board); the host link is the Altera JTAG-to-Avalon master,
// whose TCK crossing is inside the vendor IP. Nothing here computes any part of the network: the harness only
// supplies the input stream, starts frames, and reads results and counters.
//
// Input sources (MODE[1:0]); all feed one 8-entry skid register FIFO in front of m4_top's in_valid / in_ready port:
//   0 STREAM  : host words go through the input buffer IBUF (2^IBUF_AW words) used as a circular FIFO; m4 consumes
//               them as they arrive (JTAG-limited). A data write waits (Avalon waitrequest) while IBUF is full; if
//               no frame runs for 2^WD_BITS cycles of such a stall, the word is dropped (ERR_OVF) so a host that sends
//               more words than its frames consume cannot hang the link. A new frame does NOT drop buffered words
//               (they belong to the next frame); a restart that
//               should drop them writes FLUSH together with START.
//   1 REPLAY  : the host loads one frame's complete input stream into IBUF (from address 0), then every START replays
//               words 0..REPLAY_LEN-1 at line rate. IBUF then holds a whole frame: it is HARNESS memory (a stand-in
//               for a line-rate sensor), reported separately from the accelerator, and only built deep enough for
//               frames that fit (IBUF_AW per build).
//   2 PATTERN : an on-chip generator produces a deterministic diagnostic image at line rate in exactly the order m4
//               consumes it (pass crops, raster, NG words per pixel), with no image memory:
//                 lane l of word (y, x, g) = (((TY[y].l + TX[x].l) mod 2^IN_W) ^ TB[g].l ^ KEY.l) & mask,
//               mask = LAST_MASK for the last channel group (lanes of channels >= C cleared), else all ones.
//               The host recomputes the same image (scripts/bv_common.py) for the integer reference.
// Per frame, after m4's done pulse, the harness reads every logit through logit_idx into SNAP (64-bit sign-extended),
// folds them into a CRC-32 (zlib.crc32 of the little-endian 8-byte logits), and appends {frame, cls, crc, cycles} to a
// result ring. With CONT set the next frame starts by itself (sustained runs). The first frame after REF_CLR (or after
// CLR) is the reference: every later frame's {crc, cls} is compared with it (LOOP_MISMATCH; meaningful when every frame
// has the same input: REPLAY / PATTERN).
// Restart: START while a frame runs issues a new start_frame (m4g's own restart); the REPLAY / PATTERN source restarts
// one clock edge earlier, so the new frame's first word is ready when m4 raises in_ready (no starved cycle).
//
// Byte address map (32-bit Avalon; fixed read latency 5 cycles, pipelined; waitrequest only on stalled data writes):
//   0x000000 + 4*i   CSR i (read mux below; writable: 1 CTRL, 2 MODE, 3 REPLAY_LEN, 4/5 KEY, 7 SCRATCH, 48 FRAME_LIMIT,
//                    49-52 RS_BASE / RS_STEP / RS_RANGE / RS_CTRL; read-only 53-57 RS counters, 58 revision)
//   0x100000 + 4*j   input data window (write): j even = low 32 bits, j odd = high bits (push) of one input word
//   0x200000 + 4*j   SNAP logits (read): logit j/2, low (j even) / high (j odd) 32 bits
//   0x300000 + 0x40000*r + 4*j   m4 region r word j/2 (read, m4 idle only): low / high 32 bits
//   0x400000 + 4*j   IBUF word j/2 (read, no frame running): low / high 32 bits
//   0x500000 + 4*j   result ring entry j/4: field j%4 = frame id, {23'0, conflict, cls}, crc32, cyc_frame
// Unmapped / read-only accesses count in ERR_BADADDR (reads return 0xBADADD00); region / IBUF reads while a frame
// runs count in ERR_BUSYREAD (and return 0xBADADD00).
module bv_harness #(
    parameter int IN_BITS = 64,
    parameter int IN_W = 8,
    parameter int PAR = 8,
    parameter int RA_BITS = 9,
    parameter int WORD_BITS = 48,
    parameter int LOGIT_BITS = 22,
    parameter int K_CLS = 14,
    parameter int IBUF_AW = 13,
    parameter int RING_AW = 10,
    parameter int WD_BITS = 26,
    parameter int N_PASS = 1,
    parameter int NG = 22,
    parameter int H_IMG = 16,
    parameter int W_IMG = 16,
    parameter logic [63:0] LAST_MASK = '1,
    parameter string PAT_CROP_FILE = "",
    parameter string PAT_Y_FILE = "",
    parameter string PAT_X_FILE = "",
    parameter string PAT_B_FILE = "",
    parameter logic [31:0] BUILD_ID = 32'h0,
    parameter logic [31:0] WORDS_PER_FRAME = 32'd0
) (
    input  logic clk,
    input  logic rst,
    input  logic [31:0] avs_address,
    input  logic avs_read,
    input  logic avs_write,
    input  logic [31:0] avs_writedata,
    output logic [31:0] avs_readdata,
    output logic avs_readdatavalid,
    output logic avs_waitrequest,
    output logic m4_rst_n,
    output logic start_frame,
    output logic in_valid,
    input  logic in_ready,
    output logic [IN_BITS-1:0] in_data,
    output logic dbg_stall,
    input  logic m4_busy,
    input  logic m4_done,
    input  logic [7:0] cls,
    output logic [7:0] logit_idx,
    input  logic signed [LOGIT_BITS-1:0] logit_data,
    input  logic [31:0] cyc_frame,
    input  logic [31:0] cyc_stream,
    input  logic [31:0] cyc_core,
    input  logic [31:0] cyc_overlap,
    input  logic [31:0] cyc_core_wait,
    input  logic [31:0] cyc_stream_wait,
    input  logic [31:0] cyc_fc,
    input  logic [31:0] in_words,
    input  logic [31:0] in_stall,
    input  logic [31:0] stem_words,
    input  logic ext_conflict,
    output logic [1:0] host_rreg,
    output logic [RA_BITS-1:0] host_raddr,
    input  logic [WORD_BITS-1:0] host_rdata
);
  localparam logic [31:0] HARNESS_ID = 32'hB0A2_0002;  // v2: hardware-timed restarts (RS), interrupted-frame counts
  localparam int D = 1 << IBUF_AW;
  localparam int PW = N_PASS > 1 ? $clog2(N_PASS + 1) : 2;
  localparam int GW = NG > 1 ? $clog2(NG) : 1;
  localparam int KW = K_CLS > 1 ? $clog2(K_CLS) : 1;
  localparam int SKID = 8;
  localparam logic [1:0] M_STREAM = 2'd0, M_REPLAY = 2'd1, M_PATTERN = 2'd2;
  initial begin
    assert (IN_BITS > 32 && IN_BITS <= 64) else $fatal(1, "bv_harness: IN_BITS must be 33..64");
    assert (WORD_BITS > 32 && WORD_BITS <= 64) else $fatal(1, "bv_harness: WORD_BITS must be 33..64");
    assert (LOGIT_BITS <= 64) else $fatal(1, "bv_harness: LOGIT_BITS > 64");
  end

  // ================================================================ address decode
  wire [3:0] aspace = avs_address[23:20];
  wire [17:0] aidx = avs_address[19:2];
  wire is_ctrl_w = avs_write && aspace == 4'd0;
  wire is_data_w = avs_write && aspace == 4'd1;

  // ================================================================ configuration registers
  logic [1:0] mode;
  logic gap_en, stall_en;
  logic [7:0] gap_thr, stall_thr;
  logic [31:0] replay_len, scratch, frame_limit;
  logic [63:0] pat_key;
  logic cont;
  logic frame_active;      // a frame was started and its snapshot has not finished

  // commands (CTRL = CSR 1)
  wire ctrl_wr = is_ctrl_w && aidx == 18'd1;
  wire cmd_start = ctrl_wr && avs_writedata[0];
  wire cmd_cont = ctrl_wr && avs_writedata[1];
  wire cmd_stop = ctrl_wr && avs_writedata[2];
  wire cmd_clr = ctrl_wr && avs_writedata[4];
  wire cmd_rst_core = ctrl_wr && avs_writedata[5];
  wire cmd_ref_clr = ctrl_wr && avs_writedata[6];
  // a MODE write (accepted only between frames) also empties the input buffer
  wire cmd_mode = is_ctrl_w && aidx == 18'd2 && !frame_active;
  wire cmd_flush = (ctrl_wr && avs_writedata[3]) || cmd_mode;

  always_ff @(posedge clk) begin
    if (rst) begin
      mode <= M_STREAM;
      gap_en <= 1'b0;
      stall_en <= 1'b0;
      gap_thr <= '0;
      stall_thr <= '0;
      replay_len <= '0;
      scratch <= '0;
      frame_limit <= '0;
      pat_key <= '0;
    end else begin
      if (is_ctrl_w && !frame_active)  // the source configuration is frozen while a frame runs
        case (aidx)
          18'd2: begin
            mode <= avs_writedata[1:0];
            gap_en <= avs_writedata[2];
            stall_en <= avs_writedata[3];
            gap_thr <= avs_writedata[15:8];
            stall_thr <= avs_writedata[23:16];
          end
          18'd3: replay_len <= avs_writedata;
          18'd4: pat_key[31:0] <= avs_writedata;
          18'd5: pat_key[63:32] <= avs_writedata;
          default: ;
        endcase
      if (is_ctrl_w && aidx == 18'd7) scratch <= avs_writedata;
      if (is_ctrl_w && aidx == 18'd48) frame_limit <= avs_writedata;
    end
  end

  // ================================================================ m4 reset (power-on and RESET_CORE: 16 cycles)
  // m4g resets synchronously; its rst_n reaches every register with a reset, so it leaves through a 4-register
  // pipeline (no reset on these registers) that the fitter may duplicate / retime for the fan-out.
  logic [4:0] core_rst_cnt;
  logic [3:0] rpipe;
  always_ff @(posedge clk) begin
    if (rst || cmd_rst_core) core_rst_cnt <= 5'd16;
    else if (core_rst_cnt != 0) core_rst_cnt <= core_rst_cnt - 1'b1;
    rpipe <= {rpipe[2:0], !(rst || core_rst_cnt != 0)};
  end
  assign m4_rst_n = rpipe[3];
  wire core_in_reset = core_rst_cnt != 0 || rpipe != 4'hF;

  // ================================================================ frame state machine + result capture
  typedef enum logic [1:0] {F_IDLE, F_RUN, F_SNAP, F_FIN} fs_t;
  fs_t fs;
  logic sf_r;              // start_frame (registered output)
  logic flush_src;         // registered copy of start_now (statistics only)
  logic [31:0] run_cyc, starve_cyc;
  logic [KW:0] sk;         // logit index being captured
  logic [3:0] sph;         // phase within one logit: 0 set idx, 1-2 wait, 3 capture, 4-11 CRC bytes
  logic [63:0] snap[K_CLS];
  logic [63:0] cur_logit;
  logic [31:0] crc, last_crc;
  logic [7:0] last_cls;
  logic [31:0] lat_cnt[10];
  logic last_conflict, last_mismatch;
  logic ref_valid;
  logic [31:0] ref_crc;
  logic [7:0] ref_cls;
  logic [31:0] frames_started, frames_done, restarts, loop_mismatch, starve_last, run_last, cnt_reset_core, ring_count;
  logic ring_we;
  logic [RING_AW-1:0] ring_wa;
  logic [127:0] ring_wd;

  function automatic logic [31:0] crc_byte(input logic [31:0] c, input logic [7:0] b);
    logic [31:0] x;
    x = c ^ {24'd0, b};
    for (int i = 0; i < 8; i++) x = x[0] ? ((x >> 1) ^ 32'hEDB8_8320) : (x >> 1);
    return x;
  endfunction

  // CONT: the next frame starts by itself unless STOP, or FRAME_LIMIT (CSR 48, 0 = none) frames are done
  wire more = frame_limit == 0 || frames_done + 1'b1 < frame_limit;
  // RS (v2): hardware-timed restart, see the RS block below
  logic rs_fire;
  wire rs_fire_now = rs_fire && fs == F_RUN;
  wire start_now = !core_in_reset && !cmd_rst_core
                   && (cmd_start || (fs == F_FIN && cont && more && !cmd_stop) || rs_fire_now);
  wire [31:0] crc_fin = ~crc;
  wire fin_mismatch = ref_valid && (ref_crc != crc_fin || ref_cls != last_cls);

  always_ff @(posedge clk) begin
    if (rst || cmd_rst_core) begin
      fs <= F_IDLE;
      frame_active <= 1'b0;
      sf_r <= 1'b0;
      flush_src <= 1'b1;
      run_cyc <= '0;
      starve_cyc <= '0;
      sk <= '0;
      sph <= '0;
      logit_idx <= '0;
      ring_we <= 1'b0;
      cont <= 1'b0;
      if (rst) begin
        frames_started <= '0; frames_done <= '0; restarts <= '0; loop_mismatch <= '0; ring_count <= '0;
        ref_valid <= 1'b0; ref_crc <= '0; ref_cls <= '0; last_crc <= '0; last_cls <= '0; starve_last <= '0;
        run_last <= '0; last_conflict <= 1'b0; last_mismatch <= 1'b0; cnt_reset_core <= '0; crc <= '0;
        for (int i = 0; i < 10; i++) lat_cnt[i] <= '0;
      end else cnt_reset_core <= cnt_reset_core + 1'b1;
    end else begin
      sf_r <= 1'b0;
      flush_src <= 1'b0;
      ring_we <= 1'b0;
      if (cmd_cont) cont <= 1'b1;
      if (cmd_stop) cont <= 1'b0;
      if (fs == F_FIN && !more && !cmd_cont) cont <= 1'b0;  // FRAME_LIMIT reached: the run ends
      if (cmd_clr) begin
        frames_started <= '0; frames_done <= '0; restarts <= '0; loop_mismatch <= '0; ring_count <= '0;
      end
      if (cmd_ref_clr || cmd_clr) ref_valid <= 1'b0;
      // F_FIN: record the finished frame (a CONT start in the same cycle is handled below)
      if (fs == F_FIN) begin
        frames_done <= frames_done + 1'b1;
        last_crc <= crc_fin;
        last_mismatch <= fin_mismatch;
        if (fin_mismatch) loop_mismatch <= loop_mismatch + 1'b1;
        if (!ref_valid) begin
          ref_valid <= 1'b1;
          ref_crc <= crc_fin;
          ref_cls <= last_cls;
        end
        ring_we <= 1'b1;
        ring_wa <= RING_AW'(ring_count);
        ring_wd <= {lat_cnt[0], crc_fin, 23'd0, last_conflict, last_cls, frames_done};
        ring_count <= ring_count + 1'b1;
      end
      if (start_now) begin
        sf_r <= 1'b1;
        flush_src <= 1'b1;
        frame_active <= 1'b1;
        fs <= F_RUN;
        run_cyc <= '0;
        starve_cyc <= '0;
        frames_started <= frames_started + 1'b1;
        if (frame_active && fs != F_FIN) restarts <= restarts + 1'b1;
      end else begin
        case (fs)
          F_RUN: begin
            run_cyc <= run_cyc + 1'b1;
            if (in_ready && !in_valid) starve_cyc <= starve_cyc + 1'b1;
            if (m4_done) begin
              fs <= F_SNAP;
              sk <= '0;
              sph <= '0;
              crc <= 32'hFFFF_FFFF;
              last_conflict <= ext_conflict;
              lat_cnt[0] <= cyc_frame; lat_cnt[1] <= cyc_stream; lat_cnt[2] <= cyc_core; lat_cnt[3] <= cyc_overlap;
              lat_cnt[4] <= cyc_core_wait; lat_cnt[5] <= cyc_stream_wait; lat_cnt[6] <= cyc_fc;
              lat_cnt[7] <= in_words; lat_cnt[8] <= in_stall; lat_cnt[9] <= stem_words;
              last_cls <= cls;
              run_last <= run_cyc + 1'b1;
              starve_last <= starve_cyc;
            end
          end
          F_SNAP: begin
            // m4_head registers logit_data <= logits[logit_idx]: capture two cycles after the index is set
            sph <= sph + 1'b1;
            if (sph == 4'd0) logit_idx <= 8'(sk);
            if (sph == 4'd3) begin
              cur_logit <= 64'(logit_data);
              snap[sk[KW-1:0]] <= 64'(logit_data);
            end
            if (sph >= 4'd4) crc <= crc_byte(crc, cur_logit[(sph - 4'd4) * 8 +: 8]);
            if (sph == 4'd11) begin
              sph <= '0;
              if (sk == (KW + 1)'(K_CLS - 1)) fs <= F_FIN;
              else sk <= sk + 1'b1;
            end
          end
          F_FIN: begin
            frame_active <= 1'b0;
            fs <= F_IDLE;
          end
          default: ;
        endcase
      end
    end
  end
  assign start_frame = sf_r;

  // ================================================================ hardware-timed restarts (RS, harness v2)
  // With RS_CTRL.0 and RS_RANGE != 0, every frame started by START or by CONT (never one started by an RS restart) is
  // restarted once, through the normal start_frame path, when run_cyc reaches RS_BASE + acc; acc then advances by
  // RS_STEP modulo RS_RANGE (RS_BASE >= 2, RS_STEP < RS_RANGE). A frame that finishes first counts as missed and acc
  // advances as well. The restarted frame runs to the end and is recorded / compared like any other frame. RS_BUSY
  // counts restarts of any cause that interrupt an m4 frame in progress (m4 busy); RS_IDLE counts the others (e.g. a
  // restart during the harness result capture). Configuration writes (CSR 49-52) are accepted between frames only.
  logic [31:0] rs_base, rs_step, rs_range, rs_acc, rs_off_m1, rs_count, rs_missed, rs_busy, rs_idle, rs_last_m4cyc;
  logic rs_en, rs_armed;
  wire rs_cfg_w = is_ctrl_w && !frame_active && (aidx == 18'd49 || aidx == 18'd50 || aidx == 18'd51 || aidx == 18'd52);
  // next acc in two registered stages (the single-cycle add / compare / subtract was the worst path of the first v2
  // build: -0.206 ns at 250 MHz); acc changes at most once per frame, so rs_next_r is current when it is used
  logic [32:0] rs_sum_r;
  logic [31:0] rs_next_r;
  always_ff @(posedge clk) begin
    rs_sum_r <= 33'(rs_acc) + 33'(rs_step);
    rs_next_r <= rs_sum_r >= 33'(rs_range) ? 32'(rs_sum_r - 33'(rs_range)) : 32'(rs_sum_r);
  end
  always_ff @(posedge clk) begin
    if (rst) begin
      rs_base <= '0; rs_step <= '0; rs_range <= '0; rs_en <= 1'b0;
    end else if (rs_cfg_w)
      case (aidx)
        18'd49: rs_base <= avs_writedata;
        18'd50: rs_step <= avs_writedata;
        18'd51: rs_range <= avs_writedata;
        default: rs_en <= avs_writedata[0];
      endcase
  end
  always_ff @(posedge clk) begin
    rs_off_m1 <= rs_base + rs_acc - 32'd1;
    if (rst || cmd_clr) begin
      rs_count <= '0; rs_missed <= '0; rs_busy <= '0; rs_idle <= '0; rs_last_m4cyc <= '0;
    end
    if (rst || rs_cfg_w || cmd_clr || cmd_rst_core) begin
      rs_fire <= 1'b0;
      rs_armed <= 1'b0;
      if (!cmd_rst_core) rs_acc <= '0;
    end else begin
      rs_fire <= 1'b0;
      if (start_now) begin
        rs_armed <= !rs_fire_now && rs_en && rs_range != 0;  // START / CONT arm, an RS restart does not
        if (frame_active && fs != F_FIN) begin
          if (m4_busy) rs_busy <= rs_busy + 1'b1;
          else rs_idle <= rs_idle + 1'b1;
          rs_last_m4cyc <= cyc_frame;
        end
        if (rs_fire_now) begin
          rs_count <= rs_count + 1'b1;
          rs_acc <= rs_next_r;
        end
      end else if (fs == F_RUN && rs_armed && run_cyc == rs_off_m1) rs_fire <= 1'b1;  // restart at run_cyc == base + acc
      else if (fs == F_FIN && rs_armed) begin
        rs_missed <= rs_missed + 1'b1;
        rs_acc <= rs_next_r;
        rs_armed <= 1'b0;
      end
    end
  end

  // ================================================================ input buffer IBUF (simple dual-port RAM)
  logic [IBUF_AW:0] wptr, rptr;
  logic [31:0] lo_word;
  logic phase;
  logic [WD_BITS:0] wd_cnt;
  logic almost_full_r;
  logic [31:0] err_proto, err_ovf;
  wire hi_write = is_data_w && avs_address[2];
  wire lo_write = is_data_w && !avs_address[2];
  wire [IBUF_AW:0] level = wptr - rptr;
  // STREAM: circular FIFO (one entry kept free); REPLAY: linear load from address 0, full at D words
  wire buf_full_now = mode == M_REPLAY ? wptr[IBUF_AW] : (level >= (IBUF_AW + 1)'(D - 1));
  wire wd_expired = wd_cnt[WD_BITS];
  assign avs_waitrequest = hi_write && phase && mode == M_STREAM && almost_full_r && !wd_expired;

  logic [IN_BITS-1:0] ibuf[D];
  logic [IBUF_AW-1:0] ram_wa;
  logic [IN_BITS-1:0] ram_wd;
  logic ram_we;
  always_ff @(posedge clk) if (ram_we) ibuf[ram_wa] <= ram_wd;

  always_ff @(posedge clk) begin
    if (rst) begin
      wptr <= '0;
      phase <= 1'b0;
      wd_cnt <= '0;
      almost_full_r <= 1'b0;
      ram_we <= 1'b0;
      err_proto <= '0;
      err_ovf <= '0;
    end else begin
      ram_we <= 1'b0;
      almost_full_r <= buf_full_now;
      wd_cnt <= (avs_waitrequest && !frame_active) ? wd_cnt + 1'b1 : '0;  // counts only while no frame can consume
      if (cmd_clr) begin
        err_proto <= '0;
        err_ovf <= '0;
      end
      if (cmd_flush || cmd_rst_core) begin
        wptr <= '0;
        phase <= 1'b0;
      end else if (lo_write) begin
        if (phase) err_proto <= err_proto + 1'b1;  // low word twice: the first one is replaced
        lo_word <= avs_writedata;
        phase <= 1'b1;
      end else if (hi_write && !avs_waitrequest) begin
        phase <= 1'b0;
        if (!phase || mode == M_PATTERN) err_proto <= err_proto + 1'b1;  // high word without low word / PATTERN
        else if (wd_expired || buf_full_now) err_ovf <= err_ovf + 1'b1;  // dropped: watchdog (STREAM) / full (REPLAY)
        else begin
          ram_we <= 1'b1;
          ram_wa <= wptr[IBUF_AW-1:0];
          ram_wd <= IN_BITS'({avs_writedata, lo_word});
          wptr <= wptr + 1'b1;
        end
      end
    end
  end

  // ================================================================ source: RAM reader / pattern generator -> skid
  logic [IN_BITS-1:0] skid[SKID];
  logic [2:0] sk_wr, sk_rd;
  logic [3:0] sk_cnt;
  logic [2:0] rv;                // RAM read pipeline valid (issue -> ram_ra, ram_q, ram_q2)
  logic [IBUF_AW-1:0] ram_ra;
  logic [IN_BITS-1:0] ram_q, ram_q2;
  logic [2:0] pv;                // pattern pipeline valid
  logic [IN_BITS-1:0] pat_word;
  logic gap_r;
  logic [31:0] lfsr, lfsr_n;
  logic rd_dbg;
  logic [IBUF_AW-1:0] rd_dbg_addr;
  logic flush_cmd_r;

  always_ff @(posedge clk) flush_cmd_r <= !rst && (cmd_flush || cmd_rst_core);
  // REPLAY / PATTERN restart with every frame; STREAM keeps buffered words unless FLUSH is written
  wire src_clear = rst || flush_cmd_r || (start_now && mode != M_STREAM);
  wire [3:0] inflight = mode == M_PATTERN ? 4'(pv[0]) + 4'(pv[1]) + 4'(pv[2]) : 4'(rv[0]) + 4'(rv[1]) + 4'(rv[2]);
  wire room = sk_cnt + inflight < 4'(SKID - 1);
  wire src_run = frame_active;
  wire ram_avail = mode == M_STREAM ? rptr != wptr : mode == M_REPLAY ? 32'(rptr) < replay_len : 1'b0;
  wire ram_issue = mode != M_PATTERN && ram_avail && room && (mode == M_STREAM || src_run) && !flush_cmd_r;
  wire pop = in_valid && in_ready;
  wire push = mode == M_PATTERN ? pv[2] : rv[2];
  wire [IN_BITS-1:0] push_data = mode == M_PATTERN ? pat_word : ram_q2;

  always_ff @(posedge clk) begin
    ram_q <= ibuf[ram_ra];
    ram_q2 <= ram_q;
    if (ram_issue) ram_ra <= rptr[IBUF_AW-1:0];
    else if (!frame_active && rd_dbg) ram_ra <= rd_dbg_addr;
  end

  always_ff @(posedge clk) begin
    if (src_clear) begin
      rv <= '0;
      sk_wr <= '0;
      sk_rd <= '0;
      sk_cnt <= '0;
    end else begin
      rv <= {rv[1:0], ram_issue};
      if (push) begin
        skid[sk_wr] <= push_data;
        sk_wr <= sk_wr + 1'b1;
      end
      if (pop) sk_rd <= sk_rd + 1'b1;
      sk_cnt <= sk_cnt + 4'(push) - 4'(pop);
    end
    if (rst || cmd_flush || cmd_rst_core) rptr <= '0;
    else if (start_now && mode == M_REPLAY) rptr <= '0;  // every REPLAY frame starts at word 0
    else if (ram_issue) rptr <= rptr + 1'b1;
  end

  // xorshift32 for gap / stall injection (outputs never depend on it; only the timing does)
  always_comb begin
    lfsr_n = lfsr ^ (lfsr << 13);
    lfsr_n = lfsr_n ^ (lfsr_n >> 17);
    lfsr_n = lfsr_n ^ (lfsr_n << 5);
  end
  always_ff @(posedge clk) begin
    lfsr <= rst ? 32'h1234_5678 : lfsr_n;
    gap_r <= !rst && gap_en && lfsr[7:0] < gap_thr;
    dbg_stall <= !rst && stall_en && frame_active && lfsr[15:8] < stall_thr;
  end
  assign in_valid = sk_cnt != 0 && !gap_r && !sf_r;
  assign in_data = skid[sk_rd];

  // pattern generator: pass p, row offset yo, column offset xo, channel group g
  logic [47:0] crop_tab[N_PASS];
  logic [IN_BITS-1:0] ty[H_IMG], tx[W_IMG], tb[NG];
  initial begin
    $readmemh(PAT_CROP_FILE, crop_tab);
    $readmemh(PAT_Y_FILE, ty);
    $readmemh(PAT_X_FILE, tx);
    $readmemh(PAT_B_FILE, tb);
  end
  logic [PW-1:0] gp;
  logic [11:0] gyo, gxo, ch, cw, cy0, cx0, ay, ax;
  logic [GW-1:0] gg, ag;
  logic gdone, ag_last, tb_last_q;
  logic [IN_BITS-1:0] ty_q, tx_q, tb_q;
  wire pat_issue = src_run && mode == M_PATTERN && !gdone && room;
  always_ff @(posedge clk) begin
    if (src_clear) begin
      gp <= '0;
      gyo <= '0;
      gxo <= '0;
      gg <= '0;
      gdone <= 1'b0;
      pv <= '0;
      {cy0, cx0, ch, cw} <= crop_tab[0];
    end else begin
      pv <= {pv[1:0], pat_issue};
      if (pat_issue) begin
        ay <= cy0 + gyo;
        ax <= cx0 + gxo;
        ag <= gg;
        ag_last <= gg == GW'(NG - 1);
        if (gg != GW'(NG - 1)) gg <= gg + 1'b1;
        else begin
          gg <= '0;
          if (gxo != cw - 1'b1) gxo <= gxo + 1'b1;
          else begin
            gxo <= '0;
            if (gyo != ch - 1'b1) gyo <= gyo + 1'b1;
            else begin
              gyo <= '0;
              if (gp == PW'(N_PASS - 1)) gdone <= 1'b1;
              else begin
                gp <= gp + 1'b1;
                {cy0, cx0, ch, cw} <= crop_tab[gp + 1'b1];
              end
            end
          end
        end
      end
    end
    ty_q <= ty[ay];
    tx_q <= tx[ax];
    tb_q <= tb[ag];
    tb_last_q <= ag_last;
    for (int l = 0; l < PAR; l++)
      pat_word[l*IN_W+:IN_W] <= ((IN_W'(ty_q[l*IN_W+:IN_W] + tx_q[l*IN_W+:IN_W])) ^ tb_q[l*IN_W+:IN_W]
                                 ^ pat_key[l*IN_W+:IN_W]) & (tb_last_q ? LAST_MASK[l*IN_W+:IN_W] : {IN_W{1'b1}});
  end

  // ================================================================ REPLAY underrun (REPLAY_LEN shorter than the frame)
  logic [16:0] und_cnt;
  logic [31:0] err_underrun;
  always_ff @(posedge clk) begin
    if (rst || cmd_clr) begin
      und_cnt <= '0;
      err_underrun <= '0;
    end else begin
      if (fs == F_RUN && mode == M_REPLAY && !ram_avail && sk_cnt == 0 && rv == 0 && in_ready) begin
        und_cnt <= und_cnt[16] ? und_cnt : und_cnt + 1'b1;
        if (und_cnt == 17'h0FFFF) err_underrun <= err_underrun + 1'b1;  // once per 64k starved cycles
      end else und_cnt <= '0;
    end
  end

  // ================================================================ timebase (free-running, 64 bit)
  logic [63:0] timebase;
  logic [31:0] tb_hi_shadow;
  always_ff @(posedge clk) timebase <= rst ? '0 : timebase + 1'b1;

  // ================================================================ Avalon read pipeline (latency 5) + error counters
  typedef struct packed {
    logic v;
    logic [3:0] space;
    logic [17:0] idx;
    logic [1:0] region;
    logic bad;
  } rq_t;
  rq_t r1, r2, r3, r4;
  logic [31:0] csr_q, csr_q3;
  logic [63:0] snap_q, snap_q3, val64;
  logic [127:0] ring[1 << RING_AW];
  logic [127:0] ring_q;
  logic [RING_AW-1:0] ring_ra;
  logic [31:0] err_badaddr, err_busyread;

  wire w_ok_csr = aidx == 18'd1 || aidx == 18'd2 || aidx == 18'd3 || aidx == 18'd4 || aidx == 18'd5 || aidx == 18'd7
                  || aidx == 18'd48 || (aidx >= 18'd49 && aidx <= 18'd52);
  wire w_bad = avs_write && !avs_waitrequest && ((aspace == 4'd0 && !w_ok_csr) || aspace > 4'd1);
  wire r_map_ok = aspace == 4'd0 ? aidx <= 18'd58
                : aspace == 4'd2 ? avs_address[19:3] < 17'(K_CLS)
                : aspace == 4'd3 ? 1'b1
                : aspace == 4'd4 ? avs_address[19:3] < 17'(D)
                : aspace == 4'd5 ? avs_address[19:4] < 16'(1 << RING_AW) : 1'b0;
  wire r_bad = avs_read && !r_map_ok;
  wire r_busy_bad = avs_read && r_map_ok && ((aspace == 4'd3 && (m4_busy || frame_active || core_in_reset))
                                             || (aspace == 4'd4 && frame_active));

  always_ff @(posedge clk) begin
    if (ring_we) ring[ring_wa] <= ring_wd;
    ring_q <= ring[ring_ra];
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      r1 <= '0; r2 <= '0; r3 <= '0; r4 <= '0;
      avs_readdatavalid <= 1'b0;
      err_badaddr <= '0;
      err_busyread <= '0;
      rd_dbg <= 1'b0;
    end else begin
      if (cmd_clr) begin
        err_badaddr <= '0;
        err_busyread <= '0;
      end else begin
        if (w_bad || r_bad) err_badaddr <= err_badaddr + 1'b1;
        if (r_busy_bad) err_busyread <= err_busyread + 1'b1;
      end
      // stage 1: request (the region address goes to m4 now; its RAM answers 2 cycles later)
      r1.v <= avs_read;
      r1.space <= aspace;
      r1.idx <= aidx;
      r1.region <= avs_address[19:18];
      r1.bad <= r_bad || r_busy_bad;
      rd_dbg <= avs_read && aspace == 4'd4;
      rd_dbg_addr <= IBUF_AW'(avs_address[19:3]);
      if (avs_read && aspace == 4'd3) host_raddr <= RA_BITS'(avs_address[17:3]);
      // stage 2
      r2 <= r1;
      ring_ra <= RING_AW'(r1.idx[17:2]);
      snap_q <= snap[KW'(r1.idx[17:1] < 17'(K_CLS) ? r1.idx[17:1] : 17'd0)];
      // stage 3
      r3 <= r2;
      csr_q3 <= csr_q;
      snap_q3 <= snap_q;
      // stage 4: every source captured
      r4 <= r3;
      case (r3.space)
        4'd0: val64 <= {32'd0, csr_q3};
        4'd2: val64 <= snap_q3;
        4'd3: val64 <= 64'(host_rdata);
        4'd4: val64 <= 64'(ram_q);
        4'd5: val64 <= r3.idx[1] ? ring_q[127:64] : ring_q[63:0];
        default: val64 <= '0;
      endcase
      // stage 5: 32-bit half
      avs_readdatavalid <= r4.v;
      avs_readdata <= r4.bad ? 32'hBADA_DD00 : (r4.space != 4'd0 && r4.idx[0]) ? val64[63:32] : val64[31:0];
    end
  end
  assign host_rreg = r3.region;  // net_core_m4: host_rdata = rdata[host_rreg], RAM output 2 cycles after the address

  // CSR read mux (stage 1 -> 2)
  always_ff @(posedge clk) begin
    case (r1.idx[5:0])
      6'd0: csr_q <= HARNESS_ID;
      6'd1: csr_q <= {26'd0, ref_valid, cont, 2'd0, 2'(fs)};
      6'd2: csr_q <= {8'd0, stall_thr, gap_thr, 4'd0, stall_en, gap_en, mode};
      6'd3: csr_q <= replay_len;
      6'd4: csr_q <= pat_key[31:0];
      6'd5: csr_q <= pat_key[63:32];
      6'd6: csr_q <= {23'd0, core_in_reset, last_mismatch, ext_conflict, m4_busy, frame_active,
                      fs == F_IDLE && frames_done != 0, fs == F_FIN, fs == F_SNAP, fs == F_RUN};
      6'd7: csr_q <= scratch;
      6'd8: csr_q <= 32'(level);
      6'd9: csr_q <= 32'(wptr);
      6'd10: csr_q <= timebase[31:0];
      6'd11: csr_q <= tb_hi_shadow;
      6'd12: csr_q <= frames_started;
      6'd13: csr_q <= frames_done;
      6'd14: csr_q <= restarts;
      6'd15: csr_q <= loop_mismatch;
      6'd16: csr_q <= err_proto;
      6'd17: csr_q <= err_ovf;
      6'd18: csr_q <= err_badaddr;
      6'd19: csr_q <= err_busyread;
      6'd20: csr_q <= err_underrun;
      6'd21: csr_q <= {24'd0, last_cls};
      6'd22: csr_q <= last_crc;
      6'd23: csr_q <= run_last;
      6'd24: csr_q <= starve_last;
      6'd25: csr_q <= lat_cnt[0];
      6'd26: csr_q <= lat_cnt[1];
      6'd27: csr_q <= lat_cnt[2];
      6'd28: csr_q <= lat_cnt[3];
      6'd29: csr_q <= lat_cnt[4];
      6'd30: csr_q <= lat_cnt[5];
      6'd31: csr_q <= lat_cnt[6];
      6'd32: csr_q <= lat_cnt[7];
      6'd33: csr_q <= lat_cnt[8];
      6'd34: csr_q <= lat_cnt[9];
      6'd35: csr_q <= ref_crc;
      6'd36: csr_q <= {24'd0, ref_cls};
      6'd37: csr_q <= ring_count;
      6'd38: csr_q <= BUILD_ID;
      6'd39: csr_q <= WORDS_PER_FRAME;
      6'd40: csr_q <= {8'(K_CLS), 8'(IBUF_AW), 8'(RING_AW), 8'(IN_W)};
      6'd41: csr_q <= {8'(LOGIT_BITS), 8'(WORD_BITS), 8'(IN_BITS), 8'(PAR)};
      6'd42: csr_q <= cnt_reset_core;
      6'd43: csr_q <= {31'd0, phase};
      6'd44: csr_q <= {16'(N_PASS), 16'(NG)};
      6'd45: csr_q <= {16'(H_IMG), 16'(W_IMG)};
      6'd46: csr_q <= 32'(D);
      6'd47: csr_q <= {31'd0, last_conflict};
      6'd48: csr_q <= frame_limit;
      6'd49: csr_q <= rs_base;
      6'd50: csr_q <= rs_step;
      6'd51: csr_q <= rs_range;
      6'd52: csr_q <= {31'd0, rs_en};
      6'd53: csr_q <= rs_count;
      6'd54: csr_q <= rs_missed;
      6'd55: csr_q <= rs_busy;
      6'd56: csr_q <= rs_idle;
      6'd57: csr_q <= rs_last_m4cyc;
      6'd58: csr_q <= 32'd2;  // harness revision
      default: csr_q <= '0;
    endcase
  end
  // consistent 64-bit timebase: a read of TB_LO (CSR 10) latches the high half returned by CSR 11
  always_ff @(posedge clk) if (avs_read && aspace == 4'd0 && aidx == 18'd10) tb_hi_shadow <= timebase[63:32];
endmodule
