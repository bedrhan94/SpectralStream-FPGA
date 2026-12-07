# Verification

Each verification mode checks something different. This page says exactly what.

## Smoke test (no data, no training)

`verification/smoke_test.sh`. See the header of the script. It byte-compiles the Python code, rebuilds the `m4g`
reference RTL, regenerates a synthetic 3-band 32 x 32 network and compares it with the recorded digest, then simulates
`m4g_r1` in two configurations (and `m4g` in one) against the integer reference, including a restart. Frame cycle
counts are compared with `results/rtl/m4_matrix_m4g_r1.json`. A last step checks the tiled software reference for
image sizes that are not multiples of 4 (`verification/check_tiled_ref_sizes.py`). Runtime is under a minute on a
desktop CPU.

## RTL against the integer reference

`rtl/m4g_r1/run_m4.py` packs one integer export (`netgen_m4.py`), copies the RTL, builds a Verilator model through
cocotb and runs `rtl/m4g_r1/test_m4.py`:

```bash
source env.sh v3
python rtl/m4g_r1/run_m4.py --export <export dir> --tf <tile size> --stem_mode full|tile \
    [--n 2] [--gap 0.2] [--stall 0.2] [--seed 1] [--pattern export|random|allmax] --tag <name>
# -> $SATX_V3_ROOT/03_RTL/sim/m4/<name>/<export>_<mode>_tf<k>[_<pattern>]/summary.json
```

For every image the test compares, without tolerance, with `flow.quant.int_forward`:

- the stem words written to region S;
- every word of every body layer of every tile;
- the final map, all logits and the class.

Inputs come from the export's `vectors.npz` (`--pattern export`), from random integers or from all-maximum values.
Random input gaps (`--gap`) and stem-writer stalls (`--stall`) change the timing but must not change any value.
Unless disabled, each run also restarts a frame in the middle and checks that the restarted frame is exact. Cycle
counts are reported per image; with `--gap 0 --stall 0` they are the clean figures used for latency.

The shipped exports contain `model.json` and `model.npz` but no `vectors.npz` (the vectors are dataset images). Use
`--pattern random` or `--pattern allmax` with them, or recreate the vectors from the prepared validation split with
`scripts/make_export_vectors.py`.

## Verification matrix

`rtl/m4g_r1/m4_matrix.py` runs 45 cases: real So2Sat and EuroSAT-MS exports with every stem type and quantization arm,
synthetic 3-, 13-, 37- and 202-band networks at 32, 64 and 128 pixels, 1 to 16 tiles including tile sizes that do not
divide the map, both stem modes, extreme and random inputs, and runs without gaps or stalls. It needs the
corresponding exports in the work tree. The recorded result for `m4g_r1` is `results/rtl/m4_matrix_m4g_r1.json`.

## Descriptor field widening

`rtl/nout/` widens one 16-bit field of the base descriptor packing for 32-channel stems at 128 x 128, inside the
packing process only. `test_nout.py` tests field limits and overflow rejection; `check_equiv.py` checks that packs
which do not need the widening are byte-identical with and without it. Records: `results/rtl/nout_tests.json`,
`results/rtl/nout_equiv_check.json`.

## Tiled software reference

`spectral/tiled_ref.py` computes a network tile by tile with halos in software; `spectral/test_tiled_ref.py` checks
that it equals the untiled `int_forward` for many networks and tile sizes. Record: `results/rtl/tiled_ref_tests.json`.
All those networks have image sizes that are multiples of 4. The first release computed the final map as
`H // 4, W // 4` and was wrong for other sizes; the corrected version is checked for such sizes by
`verification/check_tiled_ref_sizes.py` (record on two real exports: `results/rtl/tiled_ref_sizes.json`).

## Board harness simulation

`hardware/board/scripts/bv_sim.py` simulates the board harness together with one pack in Verilator, driven only
through the Avalon-MM port, with the operations the host performs over JTAG (`test_bv.py` lists them): link and
geometry registers; STREAM frames (logits, class, on-chip CRC, stem map read back from region S); back-to-back frames;
REPLAY at line rate with repeated starts and loops; injected gaps and stalls; PATTERN frames; restarts during the
stream and during the core; core reset; and malformed or illegal accesses.

## Board experiments

`hardware/board/scripts/bv_board.py` runs on the DE23-Lite through System Console ([HARDWARE_SETUP.md](HARDWARE_SETUP.md)).

| Experiment | What is compared |
|---|---|
| `link` | Harness ID, scratch register, build ID, JTAG bandwidth |
| `replay` | Line-rate frames from the on-chip buffer; repeats must give the same class and CRC; region contents read back |
| `e2e` | End-to-end latency of STREAM frames including the JTAG link |
| `sweep` | STREAM over the validation inputs: class and CRC-32 of all logits against the integer reference |
| `sustain` | Continuous on-chip loop for a fixed time; every frame's class and CRC must equal the first frame's |
| `restart`, `rdiag`, `rs_known`, `rs_sweep` | Restarts at host-timed or hardware-timed offsets; the restarted frames are checked |
| `faults` | Malformed transactions and error injection; error counters |
| `pattern` | PATTERN frames; the stem region read back and compared with the integer reference |

**CRC and full read-back.** In `sweep`, `sustain` and most restart tests the board result is a CRC-32 computed on chip
over all logits, plus the class. A CRC match means the logits agree with the reference up to the small probability of
a CRC-32 collision; it is not a value-by-value comparison. Full read-back of every logit (and, where stated, of the
stem map or body regions) was done on subsets: STREAM frames in simulation, targeted restarts, `replay` and
`pattern`. Each record states which comparison it used.

**Restart coverage.** The hardware-timed restart sweeps step the restart offset through part of each frame and repeat
one input. They show the absence of failures at the tested offsets; they do not cover every restart cycle of every
input.

## Timing reports

`rtl/quartus_timing.py` reads the Quartus timing report strictly. The reportable clock is the minimum of the
restricted Fmax, the setup-slack Fmax and the recovery-slack Fmax. Hold, removal and clock checks must also pass.
`hardware/board/scripts/bv_build.py` applies the same parser to every clock of a board build.
A slack of at least -0.002 ns counts as zero (`SLACK_TOL_NS`): at the reportable clock the binding slack is zero by
construction and is recomputed from rounded report values. The docstring of `signoff` says `ok = all >= 0`; the
tolerance applies there too. The most negative slack accepted in the recorded core-only compiles is -0.00012 ns.
