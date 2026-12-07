// m4_tb.sv - simulation wrapper of an M4 pack (m4_pack.sv): same ports, plus a trace file (+TRACE=<path>) with
//   F               frame start (start_frame)
//   P               stream pass start
//   T               core tile run start (current frame)
//   E <addr> <data> stem word written into region S (external port)
//   W <layer> <reg> <addr> <data>   every core region write (all layers: intermediate tensors)
//   N <data>        final-layer word seen by the head (pool input)
// The testbench compares the trace with flow.quant.int_forward after each frame (test_m4.py).
module m4_tb #(parameter int IN_BITS = 64, parameter int RA_BITS = 12, parameter int WORD_BITS = 48,
              parameter int LOGIT_BITS = 56) (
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
  integer fd;
  string path;
  initial begin
    fd = 0;
    if ($value$plusargs("TRACE=%s", path)) fd = $fopen(path, "w");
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
endmodule
