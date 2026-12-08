// m4_tb_r4.sv - R4 copy of 03_RTL/m4g_r1/m4_tb.sv (simulation wrapper only; the accelerator RTL is unchanged).
// Same ports and the same +TRACE file as m4_tb.sv, plus a cycle-stamped event log (+EVLOG=<path>):
//   PS <cyc> <p>      stream pass p starts (s_start)          PD <cyc>      stream pass completes
//   TS <cyc> <t>      core tile t starts (c_start)            TD <cyc>      core tile completes
//   D  <cyc>          frame done
//   V  <cyc> <addr>   buffer-ownership violation: a stem word is written into the S buffer of the tile the core is
//                     still running (tile mode only). For two buffers the half is decided by the address; with one
//                     buffer (every s_base 0) any stem write during a core run is a violation.
// <cyc> is the frame cycle counter cyc_frame.
module m4_tb #(parameter int IN_BITS = 64, parameter int RA_BITS = 12, parameter int WORD_BITS = 48,
              parameter int LOGIT_BITS = 56, parameter int N_PASS_TB = 1) (
    input  logic clk, input logic rst_n, input logic start_frame,
    input  logic in_valid, output logic in_ready, input logic [IN_BITS-1:0] in_data,
    input  logic dbg_stall, output logic busy, output logic done, output logic [7:0] cls,
    input  logic [7:0] logit_idx, output logic signed [LOGIT_BITS-1:0] logit_data,
    output logic [31:0] cyc_frame, output logic [31:0] cyc_stream, output logic [31:0] cyc_core,
    output logic [31:0] cyc_overlap, output logic [31:0] cyc_core_wait, output logic [31:0] cyc_stream_wait,
    output logic [31:0] cyc_fc, output logic [31:0] in_words, output logic [31:0] in_stall,
    output logic [31:0] stem_words, output logic ext_conflict,
    input  logic [1:0] host_rreg, input logic [RA_BITS-1:0] host_raddr, output logic [WORD_BITS-1:0] host_rdata
);
  m4_pack u (.*);
  integer fd, fe;
  string path, epath;
  initial begin
    fd = 0;
    fe = 0;
    if ($value$plusargs("TRACE=%s", path)) fd = $fopen(path, "w");
    if ($value$plusargs("EVLOG=%s", epath)) fe = $fopen(epath, "w");
  end
  always @(posedge clk) if (fd != 0 && rst_n) begin
    if (start_frame) $fwrite(fd, "F\n");
    if (u.u_m4.s_start) $fwrite(fd, "P\n");
    if (u.u_m4.c_start) $fwrite(fd, "T\n");
    if (u.u_m4.ext_we_r) $fwrite(fd, "E %0d %0h\n", u.u_m4.ext_waddr_r, u.u_m4.ext_wdata_r);
    if (u.u_m4.u_core.out_we && u.u_m4.u_core.busy)
      $fwrite(fd, "W %0d %0d %0d %0h\n", u.u_m4.u_core.layer, u.u_m4.u_core.d.out_reg, u.u_m4.u_core.out_waddr,
              u.u_m4.u_core.out_wdata);
    if (u.u_m4.fin_we && u.u_m4.run_valid) $fwrite(fd, "N %0h\n", u.u_m4.fin_wdata);
    if (done) $fflush(fd);
  end
  // ---------------------------------------------------------------- R4 event log and buffer-ownership monitor
  localparam int NP = N_PASS_TB;  // = the pack's N_PASS (set by run_m4_r4.py)
  logic [23:0] half_b, tile_b;
  logic viol;
  always_comb begin
    half_b = (NP > 1) ? u.u_m4.pass_rom[1][39:16] : 24'd0;
    tile_b = (NP > 1) ? u.u_m4.pass_rom[u.u_m4.t_idx][39:16] : 24'd0;
    if (NP <= 1) viol = 1'b0;
    else if (half_b == 24'd0) viol = u.u_m4.ext_we_r && u.u_m4.run_valid;
    else viol = u.u_m4.ext_we_r && u.u_m4.run_valid &&
                ((tile_b != 24'd0) == (24'(u.u_m4.ext_waddr_r) >= half_b));
  end
  logic done_q = 1'b0;
  always @(posedge clk) done_q <= done;
  always @(posedge clk) if (fe != 0 && rst_n) begin
    if (start_frame) $fwrite(fe, "F %0d\n", cyc_frame);
    if (u.u_m4.s_start) $fwrite(fe, "PS %0d %0d\n", cyc_frame, u.u_m4.p_idx);
    if (u.u_m4.ps == 2'd3 && u.u_m4.s_done && !u.u_m4.s_start) $fwrite(fe, "PD %0d\n", cyc_frame);
    if (u.u_m4.c_start) $fwrite(fe, "TS %0d %0d\n", cyc_frame, u.u_m4.t_idx);
    if (u.u_m4.cs == 3'd3 && u.u_m4.c_done) $fwrite(fe, "TD %0d\n", cyc_frame);
    if (viol) $fwrite(fe, "V %0d %0d\n", cyc_frame, u.u_m4.ext_waddr_r);
    if (done && !done_q) begin
      $fwrite(fe, "D %0d\n", cyc_frame);
      $fflush(fe);
    end
  end
endmodule
