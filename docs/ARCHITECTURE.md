# Architecture

The accelerator executes one image (frame) at a time, from the pixel stream to the class index. The design goal is
that on-chip memory should not grow with the size of the raw input cube. The input is streamed, the first layer is
computed on the fly, and the rest of the network works on spatial tiles.

```
host / harness pixel stream (ceil(C/8) words of 8 bands per pixel, raster order, one crop per pass)
   |  in_valid / in_ready
   v
stream_conv_v4  -- line buffer (LB_ROWS rows of the crop) + 8x8 MAC array, band groups accumulated per output
   |  out_valid / out_ready (credit FIFO)
   v
stem writer --> region S of net_core_m4
                     |
                     v
net_core_m4 -- one 8x8 MAC engine, layer descriptors, regions 0..2 + S, per-tile descriptor slices
                     |  final-layer outputs (snooped)
                     v
m4_head -- integer global pooling over all tiles, fully connected layer, arg-max --> class, logits
```

All modules are in `rtl/m4g_r1/`. The parameters of one network (bit widths, depths, ROM files, tables) are written
by the packer into `m4_pack.sv`, a wrapper that instantiates `m4_top`.

## Spectral streaming stem (`stream_conv_v4.sv`)

- **Input format.** Each pixel arrives as `NG = ceil(C/8)` words. Word `g` carries bands `8g` to `8g+7`, `IN_W` bits
  each (8 or 6 bits, depending on the input coding). Pixels arrive in raster order over the crop of the current pass.
- **Line buffer.** Only `LB_ROWS` rows of the crop are stored (default 4), with `NG` words per pixel. The writer may
  fill crop row `i` only when the rows that still need it have been consumed, which gives backpressure on
  `in_ready`. The full image is never stored.
- **Accumulation.** For every output item (pixel x group of 8 output channels), the `KS x KS` taps of all `NG` band
  groups are accumulated as signed partial sums. Bias, requantization `(acc * M + 2^(sh-1)) >>> sh` and clamping are
  applied once, after the last group. `KS` is 3 (dense or filter-SVD first convolution) or 1 (pointwise-first stem).
- **Crop and window.** The crop size and the output window are runtime values. Taps outside the crop read zero; the
  packer chooses each crop as the window plus its halo, clipped to the image, so a tap leaves the crop only at an
  image border, where the untiled layer pads with zeros anyway.

## Body core (`net_core_m4.sv`)

- One 8 x 8 multiply-accumulate engine runs all remaining layers in sequence, controlled by layer descriptors stored
  in a ROM. Weights, per-channel bias, multipliers and shifts are in ROMs written by the packer.
- Output modes: convolution with clamping; projection shortcut (stored as 16-bit values); residual addition with a
  projected shortcut; residual addition with an identity shortcut that is requantized on the fly.
- Activations are kept in four region memories, each with one read and one write port. Region S holds the stem map;
  regions 0 to 2 are assigned to the body tensors by liveness.

## Tiling and halos (`m4_top.sv`, `netgen_m4.py`, `rtl/packer/netgen_tile.py`)

- The final feature map is cut into `tf x tf` tiles. For each tile, the packer derives the region of every
  intermediate tensor that the tile depends on, going backwards through the layers, and clips it to the tensor. Where
  regions of neighbouring tiles overlap (halos), the values are computed again for each tile.
- Each tile gets its own slice of layer descriptors. The core runs tiles one after the other.
- **Tile stem mode.** Pass `t` streams tile `t`'s crop (stem region plus halo). The stream unit writes that stem into
  half `t mod 2` of region S while the core works on tile `t - 1`. Input pixels in the halos are read more than once.
- **Full stem mode.** One pass streams the whole image once and writes the whole stem map into S. The first body layer
  of each tile reads its window of that map through a stride field of the descriptor.
- A pass table (crop, output window, S base address, how many core tiles must have finished) and a tile table
  (descriptor base, how many passes must be complete) drive the schedule.

The choice of tile size and stem mode trades on-chip memory against recomputation and input re-reads. The records in
`results/hardware/` (synthesis per configuration) and `results/hardware/tiling_strategies.json` show these trade-offs
for the evaluated networks.

## Head (`m4_head.sv`)

The final layer's outputs are summed per channel over all positions of all tiles (integer global pooling, no
division; the scale is folded into the classifier). The fully connected layer uses one multiplier and integer
weights. The class is the first maximum of the logits, as `torch.argmax`.

## Frame control and the restart fix

- `start_frame` starts or restarts a frame at any time. A core run of an aborted frame finishes in the background and
  its results are ignored.
- In revision `m4g`, the stem writer could accept one word of the aborted pass in the cycle that starts the new pass.
  That word became word 0 of the new stem map. `m4g_r1` gates the writer's ready signal in that cycle; the change is
  in `rtl/m4g_r1/m4_top_r1.diff`. Normal operation, including all cycle counts, is unchanged.
- The design uses a synchronous reset. Per-frame counters report the frame, stream, core, overlap, wait and head
  cycles and the numbers of input and stem words.

## Arithmetic

`flow/quant.py` is the specification: per-output-channel symmetric weights with batch normalization folded in,
per-tensor activation scales with zero point 0, unsigned activations after ReLU, signed 16-bit values on residual
paths, and the requantization above. `int_forward` computes the reference result. The RTL checks compare stem words,
every body layer of every tile, the final map, the logits and the class with it, without tolerance.

## Packer (`rtl/m4g_r1/netgen_m4.py`)

1. The base packing (`rtl/packer/netgen_cd.py`) converts an integer export into weights, constants and a layer plan.
2. The stem layer moves to the stream unit's ROMs and is removed from the core ROMs.
3. Regions are assigned (S reserved for the stem map; body tensors in regions 0 to 2 by liveness).
4. Tiles, halos, pass and tile tables are generated.
5. The head ROMs (classifier weights and bias) are written.

Output: ROM images (`*.hex`), descriptor ROM, pass and tile tables, `net_desc.svh`, `m4_pack.sv` and `m4.json`.

## Board harness (`hardware/board/rtl/`)

`bv_board_top.sv` contains the clock PLL (50 MHz board clock to the core clock), the JTAG-to-Avalon master, the reset
release and synchronizer, the harness and the accelerator pack. The harness (`bv_harness.sv`) feeds the accelerator
from three sources:

- **STREAM:** host words through an input buffer used as a FIFO with flow control;
- **REPLAY:** one frame's input stream held in the input buffer and replayed at line rate (this buffer is harness
  memory, reported separately, and only built where the frame fits);
- **PATTERN:** a deterministic on-chip test image, with no image memory.

After every frame the harness reads all logits, computes a CRC-32 over them and stores frame number, class, CRC and
cycle count in a result ring. In continuous mode it restarts frames by itself and compares each result with the first
one. Hardware-timed restarts at programmable offsets are used for the restart tests.
