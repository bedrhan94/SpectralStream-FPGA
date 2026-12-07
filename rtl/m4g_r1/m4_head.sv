// m4_head.sv: derived by V3/03_RTL/m4g/make_sync_reset.py from V3/03_RTL/m4f/m4_head.sv (sha256 8059b135e5e85229): 2 async-reset blocks -> synchronous reset (M4g)
// m4_head.sv - V3 M4 on-FPGA classification head: global pool (integer sum over every final-map position, all tiles)
// and the fully connected layer, exactly as flow.quant.int_forward:
//   pooled[c] = sum_{y,x} a[c, y, x]            (unsigned AW-bit activations, no division)
//   logit[k]  = sum_c pooled[c] * W[k, c] + b[k] (integer weights, exact)
//   cls       = argmax_k logit[k]                (first maximum, as torch.argmax)
// Pool: the final layer's output words arrive in (y, x, og) order with og innermost, so the channel group is a counter
// modulo COG. FC: one multiplier, K_CLS x COG x PAR cycles (+ pipeline), weights in a ROM of PAR-lane words.
// The product is registered twice (F3, F3b) so the DSP can use its pipeline register (a DSP with input + output
// registers only has a 4.962 ns minimum period: 201.5 MHz, mpw_probe m4dev_f16_tile4).
module m4_head #(
    parameter int PAR = 8,
    parameter int AW = 6,
    parameter int COG = 8,
    parameter int K_CLS = 17,
    parameter int FCW = 8,
    parameter int POOL_W = 20,
    parameter int LOGIT_W = 56,
    parameter string FC_W_FILE = "",
    parameter string FC_B_FILE = ""
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    clear,      // new frame: pool := 0
    input  logic                    fin_we,
    input  logic [PAR*AW-1:0]       fin_wdata,
    input  logic                    go,         // all tiles done: run the fc layer
    output logic                    busy,
    output logic                    done,       // pulse
    output logic [7:0]              cls,
    input  logic [7:0]              logit_idx,
    output logic signed [LOGIT_W-1:0] logit_data,
    output logic [31:0]             fc_cycles
);
  localparam int OGW = COG > 1 ? $clog2(COG) : 1;
  localparam int LW = PAR > 1 ? $clog2(PAR) : 1;
  localparam int KW = K_CLS > 1 ? $clog2(K_CLS) : 1;
  localparam int FA = K_CLS * COG > 1 ? $clog2(K_CLS * COG) : 1;
  logic [PAR*FCW-1:0] fcw [K_CLS * COG];
  logic [LOGIT_W-1:0] fcb [K_CLS];
  initial begin
    $readmemh(FC_W_FILE, fcw);
    $readmemh(FC_B_FILE, fcb);
  end

  // ---------------------------------------------------------------- pool
  // one adder per pool row with a one-hot (rotating) row enable: no read multiplexer in the read-modify-write path
  logic [PAR*POOL_W-1:0] pool [COG];
  logic [COG-1:0] poh;
  logic fin_we_r;
  logic [PAR*AW-1:0] fin_r;
  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      fin_we_r <= 1'b0; poh <= COG'(1);
    end else begin
      fin_we_r <= fin_we && !clear;
      if (clear) poh <= COG'(1);
      else if (fin_we_r) poh <= COG'((poh << 1) | (poh >> (COG - 1)));   // rotate (COG = 1: stays 1)
    end
  end
  always_ff @(posedge clk) begin
    fin_r <= fin_wdata;
    for (int r = 0; r < COG; r++)
      if (clear) pool[r] <= '0;
      else if (fin_we_r && poh[r])
        for (int l = 0; l < PAR; l++)
          pool[r][l * POOL_W +: POOL_W] <= pool[r][l * POOL_W +: POOL_W] + POOL_W'(fin_r[l * AW +: AW]);
  end

  // ---------------------------------------------------------------- fc (serial MAC)
  // F0 counters -> F1 pool row / weight word -> F1b registered copies -> F2 lane select -> F3 / F3b product (DSP with
  // its pipeline register) -> F4 accumulate -> F5 store + argmax compare
  logic run;
  logic [KW-1:0] k;
  logic [OGW-1:0] og;
  logic [LW-1:0] l;
  logic [FA-1:0] wa;
  logic v1, v1b, v2, v3a, v3, first1, first1b, first2, first3a, first3, last1, last1b, last2, last3a, last3;
  logic [KW-1:0] k1, k1b, k2, k3a, k3;
  logic [LW-1:0] l1, l1b;
  logic [PAR*POOL_W-1:0] prow, prow_b;
  logic [PAR*FCW-1:0] wrow, wrow_b;
  logic [POOL_W-1:0] pv;
  logic signed [FCW-1:0] wv;
  logic signed [POOL_W+FCW:0] prod0, prod;
  logic signed [LOGIT_W-1:0] acc, best, bq;
  logic lv;
  logic [KW-1:0] lk;
  logic signed [LOGIT_W-1:0] logits [K_CLS];
  wire first0 = og == '0 && l == '0;
  wire last0 = og == OGW'(COG - 1) && l == LW'(PAR - 1);
  always_ff @(posedge clk) begin
    prow <= pool[og];
    wrow <= fcw[wa];
    prow_b <= prow;
    wrow_b <= wrow;
    pv <= prow_b[l1b * POOL_W +: POOL_W];
    wv <= $signed(wrow_b[l1b * FCW +: FCW]);
    prod0 <= $signed({1'b0, pv}) * wv;
    prod <= prod0;
    bq <= $signed(fcb[k3a]);
    logit_data <= logits[logit_idx[KW-1:0]];
  end
  always_ff @(posedge clk)  /* M4g: was or negedge rst_n */ begin
    if (!rst_n) begin
      run <= 1'b0; busy <= 1'b0; done <= 1'b0; k <= '0; og <= '0; l <= '0; wa <= '0;
      v1 <= 1'b0; v1b <= 1'b0; v2 <= 1'b0; v3a <= 1'b0; v3 <= 1'b0; lv <= 1'b0; cls <= '0; fc_cycles <= '0;
    end else begin
      done <= 1'b0;
      if (go && !busy) begin
        run <= 1'b1; busy <= 1'b1; k <= '0; og <= '0; l <= '0; wa <= '0; fc_cycles <= '0;
      end else begin
        if (busy) fc_cycles <= fc_cycles + 32'd1;
        if (run) begin
          if (l == LW'(PAR - 1)) begin
            l <= '0;
            wa <= wa + FA'(1);
            if (og == OGW'(COG - 1)) begin
              og <= '0;
              if (k == KW'(K_CLS - 1)) run <= 1'b0;
              else k <= k + KW'(1);
            end else og <= og + OGW'(1);
          end else l <= l + LW'(1);
        end
      end
      v1 <= run && !(go && !busy); first1 <= first0; last1 <= last0; k1 <= k; l1 <= l;
      v1b <= v1; first1b <= first1; last1b <= last1; k1b <= k1; l1b <= l1;
      v2 <= v1b; first2 <= first1b; last2 <= last1b; k2 <= k1b;
      v3a <= v2; first3a <= first2; last3a <= last2; k3a <= k2;
      v3 <= v3a; first3 <= first3a; last3 <= last3a; k3 <= k3a;
      // F4: accumulate; F5: the finished logit is stored and compared one cycle later (a single-cycle add + compare
      // was the worst setup path, 5.2 ns, of the first M4 compile)
      if (v3) acc <= (first3 ? bq : acc) + LOGIT_W'(prod);
      lv <= v3 && last3;
      lk <= k3;
      if (lv) begin
        logits[lk] <= acc;
        if (lk == '0 || acc > best) begin best <= acc; cls <= 8'(lk); end
        if (lk == KW'(K_CLS - 1)) begin busy <= 1'b0; done <= 1'b1; end
      end
    end
  end
endmodule
