// bv_sim_top.sv - Verilator top for the board harness check: bv_harness + the frozen m4g pack (m4_pack.sv), exactly
// as wired in bv_board_top.sv, with the Avalon-MM agent port at the top (driven by scripts/test_bv.py). The PLL, the
// Reset Release IP and the JTAG master are not simulated (vendor IP); WD_BITS is shortened so the write-stall
// watchdog can be exercised. bv_cfg.svh is generated per pack by scripts/bv_pack.py.
module bv_sim_top #(
    parameter int WD_BITS = 12
) (
    input  logic        clk,
    input  logic        rst,
    input  logic [31:0] avs_address,
    input  logic        avs_read,
    input  logic        avs_write,
    input  logic [31:0] avs_writedata,
    output logic [31:0] avs_readdata,
    output logic        avs_readdatavalid,
    output logic        avs_waitrequest
);
`include "bv_cfg.svh"
`include "bv_wiring.svh"
`ifdef BV_MON
  // regression monitor (simulation only): an s_start cycle in which the stream unit still shows a word (a pending word
  // of an aborted pass), and whether the stem writer accepts it (the m4g restart defect; impossible in m4g_r1)
  always @(posedge clk)
    if (u_m4.u_m4.s_start && u_m4.u_m4.s_out_valid)
      $display("MON pending handshake=%0d cyc_frame=%0d", u_m4.u_m4.s_out_ready ? 1 : 0, h_cyc_frame);
`endif
`ifdef BV_TRACE
  // diagnosis only (Verilator +define+BV_TRACE): the m4 stream / stem-writer handshake around every start_frame
  int unsigned cyc = 0, since = 1000;
  always @(posedge clk) begin
    cyc <= cyc + 1;
    since <= h_start_frame ? 0 : (since < 1000 ? since + 1 : since);
    if (h_start_frame || since < 12)
      $display("TRACE cyc=%0d since=%0d sf=%0d ps=%0d s_start=%0d s_out_valid=%0d s_out_ready=%0d ext_we_r=%0d waddr=%0d wdata=%012h wcnt=%0d in_v=%0d in_r=%0d s_busy=%0d s_done=%0d",
               cyc, since, h_start_frame, u_m4.u_m4.ps, u_m4.u_m4.s_start, u_m4.u_m4.s_out_valid, u_m4.u_m4.s_out_ready,
               u_m4.u_m4.ext_we_r, u_m4.u_m4.ext_waddr_r, u_m4.u_m4.ext_wdata_r, u_m4.u_m4.wcnt, h_in_valid, h_in_ready,
               u_m4.u_m4.s_busy, u_m4.u_m4.s_done);
  end
`endif
endmodule
