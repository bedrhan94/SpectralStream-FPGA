// m4g_r1 (2026-12-02, owner-authorized maintenance revision of m4g): one change, s_out_ready gated by !s_start
// (restart defect, 06_Results/audit/M4G_RESTART_DEFECT_20261202.md). Everything else is byte-identical to m4g.
// m4_top.sv: derived by V3/03_RTL/m4g/make_sync_reset.py from V3/03_RTL/m4f/m4_top.sv (sha256 deb47ed107cfe3cc): 3 async-reset blocks -> synchronous reset (M4g)
// m4_top.sv - V3 M4: integrated streaming stem + tiled network body + on-FPGA head (one frame = one image).
//
//   host pixel stream --(in_valid/in_ready)--> stream_conv_v4 (own PAR x PAR MAC array; line buffer only, the image is
//   never stored) --(out_valid/out_ready, credit FIFO)--> stem writer --(ext port)--> stem region S of net_core_m4
//   --> body tiles (descriptor slices) --> final-layer snoop --> m4_head (global pool + fc + argmax) --> cls / logits
//
// Schedule (tables written by netgen_m4.py):
//   pass table  : per stream pass p: crop h x w, output window (oy0, ox0, ho, wo), S base address, and wait_core = the
//                 number of core tiles that must have finished before pass p may overwrite its S buffer;
//   tile table  : per core tile t: descriptor base and need_pass = the number of passes that must be complete.
//   "tile" stem mode : pass t = tile t's stem (crop with halo), double-buffered in two halves of S, so the stream
//                      computes tile t+1's stem while the core runs tile t (wait_core = t - 1, need_pass = t + 1);
//   "full" stem mode : one pass writes the whole stem map into S; every tile's first body layer reads its window
//                      through the in_stride field (wait_core = 0, need_pass = 1).
// No neural computation is done by the host: it only streams pixels (each pass's crop, raster order, NG words per
// pixel) and reads cls / logits. start_frame (re)starts a frame at any time: the stream restarts on pass 0 at once
// (in_ready stays low for 2 cycles), a core run of the aborted frame finishes in the background and is ignored.
// Counters (per frame): see the ports. dbg_stall blocks the stem writer (test-only backpressure; tie to 0).
module m4_top #(
    // stream (stem layer)
    parameter int PAR = 8,
    parameter int IN_W = 8,
    parameter int S_WW = 4,
    parameter int S_ACC_W = 24,
    parameter int S_OUT_LO = 0,
    parameter int S_OUT_HI = 63,
    parameter int H_MAX = 32,
    parameter int W_MAX = 32,
    parameter int NG = 2,
    parameter int S_NOG = 2,
    parameter int KS = 3,
    parameter int LB_ROWS = 4,
    parameter string S_WEIGHT_FILE = "",
    parameter string S_BIAS_FILE = "",
    parameter string S_MULT_FILE = "",
    parameter string S_SHIFT_FILE = "",
    // core
    parameter int AW = 6,
    parameter int WW = 4,
    parameter int ACC_W = 18,
    parameter int M_W = 16,
    parameter int SH_W = 6,
    parameter int N_LAYERS = 8,
    parameter int REG_DEPTH = 4096,
    parameter int REG_DEPTH0 = REG_DEPTH,
    parameter int REG_DEPTH1 = REG_DEPTH,
    parameter int REG_DEPTH2 = REG_DEPTH,
    parameter int REG_DEPTH3 = REG_DEPTH,
    parameter int S_DEPTH = 1024,
    parameter int W_DEPTH = 1024,
    parameter int K_DEPTH = 64,
    parameter int K2_DEPTH = 2,
    parameter int DESC_W = 200,
    parameter string WEIGHT_FILE = "",
    parameter string BIAS_FILE = "",
    parameter string MULT_FILE = "",
    parameter string SHIFT_FILE = "",
    parameter string MULT2_FILE = "",
    parameter string SHIFT2_FILE = "",
    parameter string DESC_FILE = "",
    // schedule
    parameter int N_PASS = 1,
    parameter int N_TILE = 1,
    parameter int L_BODY = 8,
    parameter int S_REG = 3,
    parameter string PASS_FILE = "",
    parameter string TILE_FILE = "",
    // head
    parameter int COG_FIN = 8,
    parameter int K_CLS = 17,
    parameter int FCW = 8,
    parameter int POOL_W = 20,
    parameter int LOGIT_W = 56,
    parameter string FC_W_FILE = "",
    parameter string FC_B_FILE = ""
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    start_frame,
    input  logic                    in_valid,
    output logic                    in_ready,
    input  logic [PAR*IN_W-1:0]     in_data,
    input  logic                    dbg_stall,
    output logic                    busy,
    output logic                    done,
    output logic [7:0]              cls,
    input  logic [7:0]              logit_idx,
    output logic signed [LOGIT_W-1:0] logit_data,
    output logic [31:0]             cyc_frame,
    output logic [31:0]             cyc_stream,
    output logic [31:0]             cyc_core,
    output logic [31:0]             cyc_overlap,
    output logic [31:0]             cyc_core_wait,
    output logic [31:0]             cyc_stream_wait,
    output logic [31:0]             cyc_fc,
    output logic [31:0]             in_words,
    output logic [31:0]             in_stall,
    output logic [31:0]             stem_words,
    output logic                    ext_conflict,
    input  logic [1:0]              host_rreg,
    input  logic [$clog2(REG_DEPTH)-1:0] host_raddr,
    output logic [PAR*AW-1:0]       host_rdata
);
  localparam int RA = $clog2(REG_DEPTH);
  localparam int PW = N_PASS > 1 ? $clog2(N_PASS + 1) : 2;
  localparam int TW = N_TILE > 1 ? $clog2(N_TILE + 1) : 2;
  localparam int LDW = N_LAYERS > 1 ? $clog2(N_LAYERS) : 1;
  localparam int CHW = $clog2(H_MAX + 1);
  localparam int CWW = $clog2(W_MAX + 1);
  // pass word: h, w, oy0, ox0, ho, wo (12 bit each), s_base (24), wait_core (16)  = 112 bits
  // tile word: desc_base (16), need_pass (16)                                     = 32 bits
  logic [111:0] pass_rom [N_PASS];
  logic [31:0]  tile_rom [N_TILE];
  initial begin
    $readmemh(PASS_FILE, pass_rom);
    $readmemh(TILE_FILE, tile_rom);
  end

  // ---------------------------------------------------------------- frame state
  logic f_active, run_valid, fc_go;
  logic [PW-1:0] p_idx, passes_done;
  logic [TW-1:0] t_idx, core_done_cnt;
  typedef enum logic [1:0] {PS_IDLE, PS_LOAD, PS_START, PS_RUN} ps_t;
  typedef enum logic [2:0] {CS_IDLE, CS_LOAD, CS_START, CS_RUN, CS_FC, CS_FCWAIT} cs_t;
  ps_t ps;
  cs_t cs;
  logic [111:0] pcfg;
  logic [31:0] tcfg;
  logic s_start, s_busy, s_done, s_in_ready, s_out_valid, s_out_ready;
  logic [PAR*AW-1:0] s_out_data;
  logic [31:0] s_cycles, s_in_wait, s_out_wait;
  logic c_start, c_busy, c_done;
  logic [31:0] c_cycles;
  logic ext_we_r;
  logic [RA-1:0] ext_waddr_r, wbase, wcnt;
  logic [PAR*AW-1:0] ext_wdata_r;
  logic fin_we, h_busy, h_done;
  logic [PAR*AW-1:0] fin_wdata;
  logic [31:0] h_cycles;

  wire pass_wait_ok = core_done_cnt >= TW'(pcfg[15:0]);
  wire tile_need_ok = passes_done >= PW'(tcfg[15:0]);

  // ---------------------------------------------------------------- stream sequencer + stem writer
  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      ps <= PS_IDLE; p_idx <= '0; passes_done <= '0; s_start <= 1'b0; pcfg <= '0;
      ext_we_r <= 1'b0; wbase <= '0; wcnt <= '0;
    end else begin
      s_start <= 1'b0;
      ext_we_r <= s_out_valid && s_out_ready;
      ext_waddr_r <= wbase + wcnt;
      ext_wdata_r <= s_out_data;
      if (s_out_valid && s_out_ready) wcnt <= wcnt + RA'(1);
      if (start_frame) begin
        ps <= PS_LOAD; p_idx <= '0; passes_done <= '0;
      end else begin
        case (ps)
          PS_IDLE: if (f_active && p_idx < PW'(N_PASS)) ps <= PS_LOAD;
          PS_LOAD: begin pcfg <= pass_rom[p_idx]; ps <= PS_START; end
          PS_START: if (pass_wait_ok) begin s_start <= 1'b1; wbase <= RA'(pcfg[39:16]); wcnt <= '0; ps <= PS_RUN; end
          PS_RUN: if (s_done && !s_start) begin  // done is a level held from the previous pass until start
            passes_done <= passes_done + PW'(1); p_idx <= p_idx + PW'(1); ps <= PS_IDLE;
          end
        endcase
      end
    end
  end
  // m4g_r1: gated by !s_start like in_ready. In the s_start cycle the stream unit may still show a word of an aborted
  // pass (its output queue is cleared only at the start edge); accepting it made it word 0 of the new pass.
  assign s_out_ready = !dbg_stall && ps == PS_RUN && !s_start;
  assign in_ready = s_in_ready && ps == PS_RUN && !s_start;

  stream_conv_v4 #(
      .PAR(PAR), .IN_W(IN_W), .WW(S_WW), .ACC_W(S_ACC_W), .M_W(M_W), .SH_W(SH_W), .OUT_W(AW), .OUT_LO(S_OUT_LO),
      .OUT_HI(S_OUT_HI), .H_MAX(H_MAX), .W_MAX(W_MAX), .NG(NG), .NOG(S_NOG), .KS(KS), .LB_ROWS(LB_ROWS),
      .WEIGHT_FILE(S_WEIGHT_FILE), .BIAS_FILE(S_BIAS_FILE), .MULT_FILE(S_MULT_FILE), .SHIFT_FILE(S_SHIFT_FILE)
  ) u_stream (
      .clk, .rst_n, .start(s_start),
      .cfg_h(CHW'(pcfg[111:100])), .cfg_w(CWW'(pcfg[99:88])), .cfg_oy0(CHW'(pcfg[87:76])), .cfg_ox0(CWW'(pcfg[75:64])),
      .cfg_ho(CHW'(pcfg[63:52])), .cfg_wo(CWW'(pcfg[51:40])),
      .in_valid(in_valid && ps == PS_RUN && !s_start), .in_ready(s_in_ready), .in_data,
      .out_valid(s_out_valid), .out_ready(s_out_ready), .out_data(s_out_data),
      .busy(s_busy), .done(s_done), .cycles(s_cycles), .in_wait_cycles(s_in_wait), .out_wait_cycles(s_out_wait));

  // ---------------------------------------------------------------- core sequencer + head
  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      cs <= CS_IDLE; t_idx <= '0; core_done_cnt <= '0; c_start <= 1'b0; tcfg <= '0; run_valid <= 1'b0;
      f_active <= 1'b0; busy <= 1'b0; done <= 1'b0; fc_go <= 1'b0;
    end else begin
      c_start <= 1'b0;
      done <= 1'b0;
      fc_go <= 1'b0;
      if (start_frame) begin
        cs <= CS_IDLE; t_idx <= '0; core_done_cnt <= '0; run_valid <= 1'b0; f_active <= 1'b1; busy <= 1'b1;
      end else begin
        case (cs)
          CS_IDLE:
            if (f_active && t_idx < TW'(N_TILE)) begin
              if (!c_busy) cs <= CS_LOAD;
            end else if (f_active && !h_busy) begin
              fc_go <= 1'b1; cs <= CS_FCWAIT;
            end
          CS_LOAD: begin tcfg <= tile_rom[t_idx]; cs <= CS_START; end
          CS_START: if (tile_need_ok && !c_busy) begin c_start <= 1'b1; run_valid <= 1'b1; cs <= CS_RUN; end
          CS_RUN: if (c_done) begin
            run_valid <= 1'b0; core_done_cnt <= core_done_cnt + TW'(1); t_idx <= t_idx + TW'(1); cs <= CS_IDLE;
          end
          CS_FCWAIT: if (h_done) begin f_active <= 1'b0; busy <= 1'b0; done <= 1'b1; cs <= CS_IDLE; end
          default: cs <= CS_IDLE;
        endcase
      end
    end
  end

  net_core_m4 #(
      .PAR(PAR), .AW(AW), .WW(WW), .ACC_W(ACC_W), .M_W(M_W), .SH_W(SH_W), .N_LAYERS(N_LAYERS),
      .REG_DEPTH(REG_DEPTH), .REG_DEPTH0(REG_DEPTH0), .REG_DEPTH1(REG_DEPTH1), .REG_DEPTH2(REG_DEPTH2),
      .REG_DEPTH3(REG_DEPTH3), .S_DEPTH(S_DEPTH), .W_DEPTH(W_DEPTH), .K_DEPTH(K_DEPTH), .K2_DEPTH(K2_DEPTH),
      .DESC_W(DESC_W), .WEIGHT_FILE(WEIGHT_FILE), .BIAS_FILE(BIAS_FILE), .MULT_FILE(MULT_FILE),
      .SHIFT_FILE(SHIFT_FILE), .MULT2_FILE(MULT2_FILE), .SHIFT2_FILE(SHIFT2_FILE), .DESC_FILE(DESC_FILE)
  ) u_core (
      .clk, .rst_n, .start(c_start), .n_layers(8'(L_BODY)), .desc_base(LDW'(tcfg[31:16])),
      .busy(c_busy), .done(c_done), .cycles(c_cycles),
      .host_we(1'b0), .host_wreg(2'd0), .host_waddr('0), .host_wdata('0),
      .host_rreg, .host_raddr, .host_rdata,
      .ext_we(ext_we_r), .ext_wreg(2'(S_REG)), .ext_waddr(ext_waddr_r), .ext_wdata(ext_wdata_r),
      .ext_conflict, .fin_we, .fin_wdata);

  m4_head #(
      .PAR(PAR), .AW(AW), .COG(COG_FIN), .K_CLS(K_CLS), .FCW(FCW), .POOL_W(POOL_W), .LOGIT_W(LOGIT_W),
      .FC_W_FILE(FC_W_FILE), .FC_B_FILE(FC_B_FILE)
  ) u_head (
      .clk, .rst_n, .clear(start_frame), .fin_we(fin_we && run_valid), .fin_wdata, .go(fc_go), .busy(h_busy),
      .done(h_done), .cls, .logit_idx, .logit_data, .fc_cycles(h_cycles));

  // ---------------------------------------------------------------- per-frame counters
  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      {cyc_frame, cyc_stream, cyc_core, cyc_overlap, cyc_core_wait, cyc_stream_wait, in_words, in_stall, stem_words} <= '0;
    end else if (start_frame) begin
      {cyc_frame, cyc_stream, cyc_core, cyc_overlap, cyc_core_wait, cyc_stream_wait, in_words, in_stall, stem_words} <= '0;
    end else if (f_active) begin
      cyc_frame <= cyc_frame + 32'd1;
      if (ps == PS_RUN) cyc_stream <= cyc_stream + 32'd1;
      if (run_valid) cyc_core <= cyc_core + 32'd1;
      if (ps == PS_RUN && run_valid) cyc_overlap <= cyc_overlap + 32'd1;
      if (cs == CS_START && !tile_need_ok) cyc_core_wait <= cyc_core_wait + 32'd1;
      if (ps == PS_START && !pass_wait_ok) cyc_stream_wait <= cyc_stream_wait + 32'd1;
      if (in_valid && in_ready) in_words <= in_words + 32'd1;
      if (in_valid && !in_ready) in_stall <= in_stall + 32'd1;
      if (ext_we_r) stem_words <= stem_words + 32'd1;
    end
  end
  assign cyc_fc = h_cycles;
endmodule
