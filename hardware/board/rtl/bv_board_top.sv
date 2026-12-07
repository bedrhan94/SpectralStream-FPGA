// bv_board_top.sv - DE23-Lite top for physical validation of one frozen m4g pack.
//   CLOCK_50 (PIN_A8) -> IOPLL core_pll (BV_CORE_MHZ, 250 MHz) -> JTAG-to-Avalon master + bv_harness + m4_pack, all on
//   the PLL clock (single user clock domain; the JTAG master's TCK crossing is inside the Altera IP).
//   Reset: Reset Release IP (ninit_done, high until the device is in user mode) and !pll_locked assert the core reset
//   asynchronously; it is released through a 3-flip-flop synchronizer on the core clock. System Console's
//   master_reset resets the harness (not the JTAG master itself). The harness holds m4 in reset for 16 cycles after
//   any reset and on its RESET_CORE command.
//   LEDs: held off (active low, constant), as the October power builds: no toggling load in measurement windows.
module board_top (
    input  logic       CLOCK_50,
    output logic [1:0] LED
);
  localparam int WD_BITS = 26;  // a data write stalled for 2^26 cycles (268 ms at 250 MHz) is dropped
`include "bv_cfg.svh"
  logic ninit_done, clk, pll_locked, master_reset, rst;
  rst_release u_rst_release (.ninit_done(ninit_done));
  core_pll u_pll (
      .refclk(CLOCK_50),
      .rst(ninit_done),
      .outclk_0(clk),
      .locked(pll_locked)
  );

  logic [2:0] rst_sync;
  wire arst = ninit_done || !pll_locked;
  always_ff @(posedge clk or posedge arst)
    if (arst) rst_sync <= '1;
    else rst_sync <= {rst_sync[1:0], 1'b0};
  wire rst_sys = rst_sync[2];
  always_ff @(posedge clk) rst <= rst_sys | master_reset;

  logic [31:0] avs_address, avs_readdata, avs_writedata;
  logic avs_read, avs_write, avs_waitrequest, avs_readdatavalid;
  logic [3:0] avs_byteenable;
  jtag_master u_jtag (
      .clk_clk(clk),
      .clk_reset_reset(rst_sys),
      .master_reset_reset(master_reset),
      .master_address(avs_address),
      .master_readdata(avs_readdata),
      .master_read(avs_read),
      .master_write(avs_write),
      .master_writedata(avs_writedata),
      .master_waitrequest(avs_waitrequest),
      .master_readdatavalid(avs_readdatavalid),
      .master_byteenable(avs_byteenable)
  );

`include "bv_wiring.svh"

  assign LED = 2'b11;
endmodule
