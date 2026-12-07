// bv_wiring.svh - harness <-> m4_pack wiring, shared by bv_sim_top.sv and bv_board_top.sv (identical in both).
// Expects: clk, rst, the Avalon agent signals, WD_BITS, and the BV_* localparams of bv_cfg.svh.
  logic m4_rst_n, h_start_frame, h_in_valid, h_in_ready, h_dbg_stall, h_busy, h_done, h_ext_conflict;
  logic [BV_IN_BITS-1:0] h_in_data;
  logic [7:0] h_cls, h_logit_idx;
  logic signed [BV_LOGIT_BITS-1:0] h_logit_data;
  logic [31:0] h_cyc_frame, h_cyc_stream, h_cyc_core, h_cyc_overlap, h_cyc_core_wait, h_cyc_stream_wait, h_cyc_fc;
  logic [31:0] h_in_words, h_in_stall, h_stem_words;
  logic [1:0] h_host_rreg;
  logic [BV_RA_BITS-1:0] h_host_raddr;
  logic [BV_WORD_BITS-1:0] h_host_rdata;

  bv_harness #(
      .IN_BITS(BV_IN_BITS), .IN_W(BV_IN_W), .PAR(BV_PAR), .RA_BITS(BV_RA_BITS), .WORD_BITS(BV_WORD_BITS),
      .LOGIT_BITS(BV_LOGIT_BITS), .K_CLS(BV_K_CLS), .IBUF_AW(BV_IBUF_AW), .RING_AW(BV_RING_AW), .WD_BITS(WD_BITS),
      .N_PASS(BV_N_PASS), .NG(BV_NG), .H_IMG(BV_H_IMG), .W_IMG(BV_W_IMG), .LAST_MASK(BV_LAST_MASK),
      .PAT_CROP_FILE(BV_PAT_CROP_FILE), .PAT_Y_FILE(BV_PAT_Y_FILE), .PAT_X_FILE(BV_PAT_X_FILE),
      .PAT_B_FILE(BV_PAT_B_FILE), .BUILD_ID(BV_BUILD_ID), .WORDS_PER_FRAME(BV_WORDS_PER_FRAME)
  ) u_harness (
      .clk, .rst, .avs_address, .avs_read, .avs_write, .avs_writedata, .avs_readdata, .avs_readdatavalid,
      .avs_waitrequest, .m4_rst_n, .start_frame(h_start_frame), .in_valid(h_in_valid), .in_ready(h_in_ready),
      .in_data(h_in_data), .dbg_stall(h_dbg_stall), .m4_busy(h_busy), .m4_done(h_done), .cls(h_cls),
      .logit_idx(h_logit_idx), .logit_data(h_logit_data), .cyc_frame(h_cyc_frame), .cyc_stream(h_cyc_stream),
      .cyc_core(h_cyc_core), .cyc_overlap(h_cyc_overlap), .cyc_core_wait(h_cyc_core_wait),
      .cyc_stream_wait(h_cyc_stream_wait), .cyc_fc(h_cyc_fc), .in_words(h_in_words), .in_stall(h_in_stall),
      .stem_words(h_stem_words), .ext_conflict(h_ext_conflict), .host_rreg(h_host_rreg),
      .host_raddr(h_host_raddr), .host_rdata(h_host_rdata));

  // the frozen pack: m4_pack -> m4_top (stream_conv_v4, net_core_m4, m4_head), contents unchanged
  m4_pack u_m4 (
      .clk, .rst_n(m4_rst_n), .start_frame(h_start_frame), .in_valid(h_in_valid), .in_ready(h_in_ready),
      .in_data(h_in_data), .dbg_stall(h_dbg_stall), .busy(h_busy), .done(h_done), .cls(h_cls),
      .logit_idx(h_logit_idx), .logit_data(h_logit_data), .cyc_frame(h_cyc_frame), .cyc_stream(h_cyc_stream),
      .cyc_core(h_cyc_core), .cyc_overlap(h_cyc_overlap), .cyc_core_wait(h_cyc_core_wait),
      .cyc_stream_wait(h_cyc_stream_wait), .cyc_fc(h_cyc_fc), .in_words(h_in_words), .in_stall(h_in_stall),
      .stem_words(h_stem_words), .ext_conflict(h_ext_conflict), .host_rreg(h_host_rreg),
      .host_raddr(h_host_raddr), .host_rdata(h_host_rdata));
