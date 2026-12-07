// stream_conv_v4.sv: derived by V3/03_RTL/m4g/make_sync_reset.py from V3/03_RTL/m4f/stream_conv_v4.sv (sha256 682ab7aeccf5e7a7): 2 async-reset blocks -> synchronous reset (M4g)
// stream_conv_v4.sv - V3 M4 streaming stem layer: v3c (stream_conv3x3_v3c.sv, sha recorded in M4 docs) with RUNTIME
// crop geometry and a 1x1 mode, for tile-aware streaming in front of the tiled network body (m4_top.sv).
//
// Integer semantics are those of v3c / flow.quant.run_qlayer: per output item (pixel x output group of PAR channels)
// the KS x KS taps x NG input groups are accumulated as signed partial sums; bias, (acc*M + 2^(sh-1)) >>> sh and the
// clamp [OUT_LO, OUT_HI] are applied once after the last group. Changes against v3c:
//   - H / W are maxima (H_MAX, W_MAX: line-buffer size); the crop is cfg_h x cfg_w input pixels (raster order, NG words
//     per pixel), latched at start;
//   - only the output window rows cfg_oy0 .. cfg_oy0+cfg_ho-1, columns cfg_ox0 .. cfg_ox0+cfg_wo-1 (crop coordinates,
//     stride 1, padding (KS-1)/2) are computed and emitted, raster order, output group innermost. Taps outside the
//     crop read zero: the packer chooses crop = (window + halo) clipped to the image, so a tap leaves the crop only at
//     an image border, where the untiled layer pads with zeros;
//   - KS = 1 (pointwise-first stems) or 3;
//   - line-buffer row bases slot*cfg_w are registers computed at start (no multiplier); the write pointer wraps at
//     LB_ROWS*cfg_w*NG;
//   - done also requires the whole crop to have been accepted (no input word of this pass can leak into the next).
// Flow control as v3c: the writer may fill crop row i only when i <= rows_done + LB_ROWS - 1 - PADK, where rows_done
// is the next output row to complete (starts at cfg_oy0); out_valid / out_ready from an OQ_DEPTH FIFO with credits.
//
// M4c (t3 revision, 2026-12-01; the m4b file in ../m4 is unchanged). Two register stages, integer results identical:
//   - the PAR-term dot product is summed in two registered halves (stage 2c) before dot2. In w8a8 the products are
//     DSPs and the 8-term adder after them limited the clock (setup_probe m4b w8a8: mult -> dot2, -1.63 ns at 2.5 ns);
//   - one more register after the requantization multiply (rq1c). In w8a8 the DSP output -> round adder limited the
//     clock (mult -> rnd / rq2, -1.74 ns at 2.5 ns, 236 MHz).
//   - The bias / multiplier / shift ROMs are loaded one stage later (2a instead of 1b) to stay aligned. The packing
//     constraint is unchanged: NG * KS * KS >= 4 taps per item (asserted in netgen_m4.py).
//   - Cost: +2 cycles of pipeline latency per pass.
module stream_conv_v4 #(
    parameter int PAR = 8,
    parameter int IN_W = 8,
    parameter int WW = 4,
    parameter int ACC_W = 24,
    parameter int M_W = 16,
    parameter int SH_W = 6,
    parameter int OUT_W = 8,
    parameter int OUT_LO = 0,
    parameter int OUT_HI = 255,
    parameter int H_MAX = 16,
    parameter int W_MAX = 16,
    parameter int NG = 2,
    parameter int NOG = 1,
    parameter int KS = 3,
    parameter int LB_ROWS = 4,
    parameter int OQ_DEPTH = 4,
    parameter string WEIGHT_FILE = "",
    parameter string BIAS_FILE = "",
    parameter string MULT_FILE = "",
    parameter string SHIFT_FILE = ""
) (
    input  logic                  clk,
    input  logic                  rst_n,
    input  logic                  start,
    input  logic [$clog2(H_MAX+1)-1:0] cfg_h,
    input  logic [$clog2(W_MAX+1)-1:0] cfg_w,
    input  logic [$clog2(H_MAX+1)-1:0] cfg_oy0,
    input  logic [$clog2(W_MAX+1)-1:0] cfg_ox0,
    input  logic [$clog2(H_MAX+1)-1:0] cfg_ho,
    input  logic [$clog2(W_MAX+1)-1:0] cfg_wo,
    input  logic                  in_valid,
    output logic                  in_ready,
    input  logic [PAR*IN_W-1:0]   in_data,
    output logic                  out_valid,
    input  logic                  out_ready,
    output logic [PAR*OUT_W-1:0]  out_data,
    output logic                  busy,
    output logic                  done,
    output logic [31:0]           cycles,
    output logic [31:0]           in_wait_cycles,
    output logic [31:0]           out_wait_cycles
);
  localparam int PADK = (KS - 1) / 2;
  localparam int LB_DEPTH = LB_ROWS * W_MAX * NG;
  localparam int LA = LB_DEPTH > 1 ? $clog2(LB_DEPTH) : 1;
  localparam int WDEPTH = NOG * KS * KS * NG;
  localparam int WA = WDEPTH > 1 ? $clog2(WDEPTH) : 1;
  localparam int GW = NG > 1 ? $clog2(NG) : 1;
  localparam int OGW = NOG > 1 ? $clog2(NOG) : 1;
  localparam int XW = $clog2(W_MAX + 1) + 1;   // crop columns 0 .. W_MAX (+1 bit)
  localparam int YW = $clog2(H_MAX + 1) + 1;   // crop rows 0 .. H_MAX (+1 bit: no wrap in rows_done + LB_ROWS)
  localparam int CHW = $clog2(H_MAX + 1);
  localparam int CWW = $clog2(W_MAX + 1);
  localparam int RB = $clog2(LB_ROWS * W_MAX);
  localparam int TB = NOG * KS * KS > 1 ? $clog2(NOG * KS * KS) : 1;
  localparam int PW = WW + IN_W + 1;
  localparam int DW = PW + $clog2(PAR) + 1;
  localparam int QA = OQ_DEPTH > 1 ? $clog2(OQ_DEPTH) : 1;
  localparam int CW = $clog2(OQ_DEPTH + 1);
  localparam int RS_W = ACC_W + 3;
  localparam int RP_W = RS_W + M_W + 1;
  initial begin
    if (KS != 1 && KS != 3) $error("KS must be 1 or 3");
    if (LB_ROWS < KS || LB_ROWS > 4 || LB_ROWS < 2) $error("LB_ROWS must be in [max(KS,2), 4]");
    if (OQ_DEPTH < 2 || (OQ_DEPTH & (OQ_DEPTH - 1)) != 0) $error("OQ_DEPTH must be a power of two >= 2");
  end

  logic [PAR*IN_W-1:0]     lb   [LB_DEPTH];
  logic [PAR*PAR*WW-1:0]   wrom [WDEPTH];
  logic [PAR*ACC_W-1:0]    brom [NOG];
  logic [PAR*M_W-1:0]      mrom [NOG];
  logic [PAR*SH_W-1:0]     srom [NOG];
  initial begin
    $readmemh(WEIGHT_FILE, wrom);
    $readmemh(BIAS_FILE, brom);
    $readmemh(MULT_FILE, mrom);
    $readmemh(SHIFT_FILE, srom);
  end

  // ---------------------------------------------------------------- runtime geometry (latched at start)
  logic [YW-1:0] h_r, oy0_r, oy_last_r;
  logic [XW-1:0] w_r, ox0_r, ox_last_r;
  logic [RB-1:0] sb [4];           // slot bases s * w
  logic [LA-1:0] wrap_r;           // LB_ROWS * w * NG - 1
  logic running;
  // ---------------------------------------------------------------- writer (input stream -> line buffer)
  logic [YW-1:0] wy, rows_done;
  logic [XW-1:0] wx;
  logic [GW-1:0] wg;
  logic [LA-1:0] wptr, wptr_q;
  logic          wr_q;
  logic [PAR*IN_W-1:0] wd_q;
  assign in_ready = running && (wy < h_r) && (wy <= rows_done + YW'(LB_ROWS - 1 - PADK));
  wire wr = in_valid && in_ready;
  always_ff @(posedge clk) begin
    wptr_q <= wptr;
    wd_q <= in_data;
    if (wr_q) lb[wptr_q] <= wd_q;
  end
  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      wy <= '0; wx <= '0; wg <= '0; wptr <= '0; wr_q <= 1'b0;
    end else if (start) begin
      wy <= '0; wx <= '0; wg <= '0; wptr <= '0; wr_q <= 1'b0;
    end else begin
      wr_q <= wr;
      if (wr) begin
        wptr <= (wptr == wrap_r) ? '0 : wptr + LA'(1);
        if (wg == GW'(NG - 1)) begin
          wg <= '0;
          if (wx == w_r - XW'(1)) begin
            wx <= '0;
            wy <= wy + YW'(1);
          end else wx <= wx + XW'(1);
        end else wg <= wg + GW'(1);
      end
    end
  end

  // ---------------------------------------------------------------- issue stage (one tap per cycle)
  logic [YW-1:0] oy, need_r;
  logic [XW-1:0] ox;
  logic [OGW-1:0] og;
  logic [GW-1:0] g;
  logic [1:0]  ky, kx;
  logic [2:0]  oslot;
  logic        issue_done;
  logic [CW-1:0] credits;
  wire first_tap = (ky == 2'd0) && (kx == 2'd0) && (g == '0);
  wire last_tap  = (ky == 2'(KS - 1)) && (kx == 2'(KS - 1)) && (g == GW'(NG - 1));
  wire last_og   = og == OGW'(NOG - 1);
  wire last_ox   = ox == ox_last_r;
  wire row_last  = last_tap && last_og && last_ox;
  wire rows_ok   = wy >= need_r;      // need_r = min(oy + 1 + PADK, h)
  wire issue     = running && !issue_done && (!first_tap || (rows_ok && credits != '0));
  logic signed [YW+1:0] iy;
  logic signed [XW+1:0] ix;
  assign iy = $signed({2'b0, oy}) + $signed((YW + 2)'(ky)) - (YW + 2)'(PADK);
  assign ix = $signed({2'b0, ox}) + $signed((XW + 2)'(kx)) - (XW + 2)'(PADK);
  wire pad = (iy < 0) || (iy >= $signed({2'b0, h_r})) || (ix < 0) || (ix >= $signed({2'b0, w_r}));
  // crop row oy - PADK + ky lives in slot (oslot + ky - PADK) mod LB_ROWS (oslot = slot of crop row oy)
  logic [3:0] rs, rs1;
  logic [2:0] rslot;
  always_comb begin
    rs = 4'(oslot) + 4'(ky) + 4'(LB_ROWS - PADK);  // + LB_ROWS keeps it non-negative; at most 2 * LB_ROWS
    rs1 = rs >= 4'(LB_ROWS) ? rs - 4'(LB_ROWS) : rs;
    rslot = 3'(rs1 >= 4'(LB_ROWS) ? rs1 - 4'(LB_ROWS) : rs1);
  end

  // ---------------------------------------------------------------- tap pipeline (as v3c)
  logic                  vP, padP, firstP, lastP, rowlastP;
  logic [RB-1:0]         rbP;
  logic [TB-1:0]         tbP;
  logic [GW-1:0]         gP;
  logic [OGW-1:0]        ogP, ogA, og1, og1b, og2a;  // M4c: og2a
  logic                  vA, padA, firstA, lastA, rowlastA;
  logic [LA-1:0]         raddrA;
  logic [WA-1:0]         wraddrA;
  logic                  v1, pad1, first1, last1, v1b, pad1b, first1b, last1b;
  logic                  v2a, first2a, last2a, v2, first2, last2, v3;
  logic                  v2c, first2c, last2c;  // M4c: stage 2c (dot product halves)
  logic [PAR*IN_W-1:0]   x1, x2;
  logic [PAR*PAR*WW-1:0] w1, w2;
  logic signed [PW-1:0]  prod [PAR][PAR];
  logic signed [DW-1:0]  dot2 [PAR];
  logic signed [DW-1:0]  dot1 [PAR][2];  // M4c: registered halves of the dot product
  logic signed [ACC_W+1:0] acc [PAR];
  logic                  r1v, r2v, r2bv, r2cv, r3av, r3v;  // M4c: r2cv
  logic signed [RS_W-1:0] rq0 [PAR];
  logic signed [RP_W-1:0] rq1 [PAR];
  logic signed [RP_W-1:0] rq1b [PAR];
  logic signed [RP_W-1:0] rq1c [PAR];  // M4c
  logic signed [RP_W:0]   rc1 [PAR];
  logic signed [RP_W:0]   rc1b [PAR];
  logic signed [RP_W:0]   rc1c [PAR];  // M4c
  logic signed [RP_W:0]   rnd [PAR];
  logic signed [RP_W:0]   rq2 [PAR];
  logic [PAR*SH_W-1:0]   sh1, sh1b, sh1c, sh3a;  // M4c: sh1c
  logic [PAR*ACC_W-1:0]  bq;
  logic [PAR*M_W-1:0]    mq;
  logic [PAR*SH_W-1:0]   sq;
  logic [PAR*OUT_W-1:0]  oq [OQ_DEPTH];
  logic [QA-1:0]         oq_rd, oq_wr;
  logic [CW-1:0]         oq_cnt;
  logic [PAR*OUT_W-1:0]  yclamp;
  wire oq_pop = out_valid && out_ready;
  wire item_start = issue && first_tap;
  wire [CW-1:0] credits_next = credits - CW'(item_start) + CW'(oq_pop);

  always_ff @(posedge clk) begin
    rbP <= sb[rslot[1:0]] + RB'(ix[XW-1:0]);
    tbP <= TB'(32'(og) * (KS * KS) + 32'(ky) * KS + 32'(kx));
    gP <= g;
    ogP <= og;
    raddrA <= padP ? '0 : LA'(32'(rbP) * NG + 32'(gP));
    wraddrA <= WA'(32'(tbP) * NG + 32'(gP));
    ogA <= ogP;
    x1 <= lb[raddrA];
    w1 <= wrom[wraddrA];
    og1 <= ogA;
    x2 <= x1;
    w2 <= w1;
    og1b <= og1;
    og2a <= og1b;  // M4c
    // M4c: loaded at 2a (was 1b at v1b && last1b): every later use moved by one stage (stage 2c)
    if (v2a && last2a) begin bq <= brom[og2a]; mq <= mrom[og2a]; sq <= srom[og2a]; end
  end

  // geometry registers (constant while running)
  always_ff @(posedge clk)
    if (start) begin
      h_r <= YW'(cfg_h);
      w_r <= XW'(cfg_w);
      oy0_r <= YW'(cfg_oy0);
      ox0_r <= XW'(cfg_ox0);
      oy_last_r <= YW'(cfg_oy0) + YW'(cfg_ho) - YW'(1);
      ox_last_r <= XW'(cfg_ox0) + XW'(cfg_wo) - XW'(1);
      sb[0] <= '0;
      sb[1] <= RB'(cfg_w);
      sb[2] <= RB'({cfg_w, 1'b0});
      sb[3] <= RB'({cfg_w, 1'b0}) + RB'(cfg_w);
      wrap_r <= LA'((32'(LB_ROWS) * 32'(cfg_w)) * NG - 1);
    end

  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      running <= 1'b0; done <= 1'b0; issue_done <= 1'b0; oy <= '0; ox <= '0; og <= '0; g <= '0; ky <= '0; kx <= '0;
      oslot <= '0; need_r <= '0; rows_done <= '0;
      vP <= 1'b0; vA <= 1'b0; v1 <= 1'b0; v1b <= 1'b0; v2a <= 1'b0; v2c <= 1'b0; v2 <= 1'b0; v3 <= 1'b0;
      r1v <= 1'b0; r2v <= 1'b0; r2bv <= 1'b0; r2cv <= 1'b0; r3av <= 1'b0; r3v <= 1'b0;
      oq_rd <= '0; oq_wr <= '0; oq_cnt <= '0; credits <= CW'(OQ_DEPTH);
      cycles <= '0; in_wait_cycles <= '0; out_wait_cycles <= '0;
    end else if (start) begin
      running <= 1'b1; done <= 1'b0; issue_done <= 1'b0;
      oy <= YW'(cfg_oy0); ox <= XW'(cfg_ox0); og <= '0; g <= '0; ky <= '0; kx <= '0;
      oslot <= 3'(cfg_oy0);   // the packer guarantees cfg_oy0 < LB_ROWS
      need_r <= (YW'(cfg_oy0) + YW'(1 + PADK) < YW'(cfg_h)) ? YW'(cfg_oy0) + YW'(1 + PADK) : YW'(cfg_h);
      rows_done <= YW'(cfg_oy0);
      vP <= 1'b0; vA <= 1'b0; v1 <= 1'b0; v1b <= 1'b0; v2a <= 1'b0; v2c <= 1'b0; v2 <= 1'b0; v3 <= 1'b0;
      r1v <= 1'b0; r2v <= 1'b0; r2bv <= 1'b0; r2cv <= 1'b0; r3av <= 1'b0; r3v <= 1'b0;
      oq_rd <= '0; oq_wr <= '0; oq_cnt <= '0; credits <= CW'(OQ_DEPTH);
      cycles <= '0; in_wait_cycles <= '0; out_wait_cycles <= '0;
    end else begin
      if (running) cycles <= cycles + 32'd1;
      if (running && !issue_done && first_tap && !rows_ok) in_wait_cycles <= in_wait_cycles + 32'd1;
      if (out_valid && !out_ready) out_wait_cycles <= out_wait_cycles + 32'd1;
      if (issue) begin
        if (g == GW'(NG - 1)) begin
          g <= '0;
          if (kx == 2'(KS - 1)) begin
            kx <= '0;
            if (ky == 2'(KS - 1)) begin
              ky <= '0;
              if (last_og) begin
                og <= '0;
                if (last_ox) begin
                  ox <= ox0_r;
                  if (oy == oy_last_r) issue_done <= 1'b1;
                  else begin
                    oy <= oy + YW'(1);
                    need_r <= (oy + YW'(2 + PADK) < h_r) ? oy + YW'(2 + PADK) : h_r;   // min(oy_next+1+PADK, h)
                    oslot <= (oslot == 3'(LB_ROWS - 1)) ? 3'd0 : oslot + 3'd1;
                  end
                end else ox <= ox + XW'(1);
              end else og <= og + OGW'(1);
            end else ky <= ky + 2'd1;
          end else kx <= kx + 2'd1;
        end else g <= g + GW'(1);
      end
      credits <= credits_next;
      vP <= issue; padP <= pad; firstP <= first_tap; lastP <= last_tap; rowlastP <= issue && row_last;
      vA <= vP; padA <= padP; firstA <= firstP; lastA <= lastP; rowlastA <= vP && rowlastP;
      v1 <= vA; pad1 <= padA; first1 <= firstA; last1 <= lastA;
      if (vA && rowlastA) rows_done <= rows_done + YW'(1);
      v1b <= v1; pad1b <= pad1; first1b <= first1; last1b <= last1;
      v2a <= v1b; first2a <= first1b; last2a <= last1b;
      v2c <= v2a; first2c <= first2a; last2c <= last2a;  // M4c
      v2 <= v2c; first2 <= first2c; last2 <= last2c;  // M4c: was *2a
      v3 <= v2 && last2;
      r1v <= v3; r2v <= r1v; r2bv <= r2v; r2cv <= r2bv; r3av <= r2cv; r3v <= r3av;  // M4c: r2cv
      if (r3v) begin oq[oq_wr] <= yclamp; oq_wr <= oq_wr + QA'(1); end
      if (oq_pop) oq_rd <= oq_rd + QA'(1);
      oq_cnt <= oq_cnt + CW'(r3v) - CW'(oq_pop);
      // M4: done also needs the whole crop accepted
      if (running && issue_done && credits_next == CW'(OQ_DEPTH) && wy == h_r) begin running <= 1'b0; done <= 1'b1; end
    end
  end
  assign out_valid = oq_cnt != '0;
  assign out_data = oq[oq_rd];

  always_ff @(posedge clk) begin
    for (int o = 0; o < PAR; o++)
      for (int l = 0; l < PAR; l++)
        prod[o][l] <= (v1b && !pad1b) ? PW'($signed(w2[(o * PAR + l) * WW +: WW]) * $signed({1'b0, x2[l * IN_W +: IN_W]}))
                                      : '0;
  end
  always_ff @(posedge clk) begin
    for (int o = 0; o < PAR; o++) begin  // M4c: two registered halves, then their sum
      logic signed [DW-1:0] s0, s1;
      s0 = '0;
      s1 = '0;
      for (int l = 0; l < PAR / 2; l++) s0 += DW'(prod[o][l]);
      for (int l = PAR / 2; l < PAR; l++) s1 += DW'(prod[o][l]);
      dot1[o][0] <= s0;
      dot1[o][1] <= s1;
      dot2[o] <= dot1[o][0] + dot1[o][1];
    end
  end
  always_ff @(posedge clk) begin
    for (int o = 0; o < PAR; o++)
      if (v2) acc[o] <= first2 ? (ACC_W + 2)'(dot2[o]) : acc[o] + (ACC_W + 2)'(dot2[o]);
  end
  always_ff @(posedge clk) begin
    for (int o = 0; o < PAR; o++) begin
      rq0[o] <= RS_W'(acc[o]) + RS_W'($signed(bq[o * ACC_W +: ACC_W]));
      rq1[o] <= RP_W'(rq0[o]) * RP_W'($signed({1'b0, mq[o * M_W +: M_W]}));
      rc1[o] <= (RP_W + 1)'(1) <<< (sq[o * SH_W +: SH_W] - 1);
      rq1b[o] <= rq1[o];
      rc1b[o] <= rc1[o];
      rq1c[o] <= rq1b[o];  // M4c
      rc1c[o] <= rc1b[o];  // M4c
      rnd[o] <= (RP_W + 1)'(rq1c[o]) + rc1c[o];  // M4c: was rq1b / rc1b
      rq2[o] <= rnd[o] >>> sh3a[o * SH_W +: SH_W];
    end
    sh1 <= sq;
    sh1b <= sh1;
    sh1c <= sh1b;  // M4c
    sh3a <= sh1c;  // M4c: was sh1b
  end
  always_comb begin
    for (int o = 0; o < PAR; o++) begin
      logic signed [RP_W:0] y;
      y = rq2[o];
      if (y < (RP_W + 1)'(OUT_LO)) y = (RP_W + 1)'(OUT_LO);
      if (y > (RP_W + 1)'(OUT_HI)) y = (RP_W + 1)'(OUT_HI);
      yclamp[o * OUT_W +: OUT_W] = OUT_W'(y);
    end
  end
  assign busy = running;
endmodule
