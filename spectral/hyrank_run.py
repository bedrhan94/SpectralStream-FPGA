"""
Runs the existing V3 / extension drivers on HyRANK with process-local hooks (protocol §2, §5). No shared,
original or frozen file is changed.

  v3x py 02_Software/hyrank_run.py train <train_budget.py arguments>   (float training with snapshots)
  v3x py 02_Software/hyrank_run.py pipe  <orig_pipeline.py arguments>  (PTQ / QAT / HAWQ / mixed, original flow)

Hooks (installed before any of those modules is imported, so their `from ... import` bindings see them):
  dataloaders.eurosat.info / load  -> hyrank.info / hyrank.load for datasets "hyrank_*" (other names unchanged)
  flow.data.augment                -> hyrank.augment_d4 (D4 about the anchor pixel; the MLPerf rotation / shift moves
                                      the labelled anchor and resamples spectra). The runner refuses non-HyRANK
                                      datasets, so no other campaign ever runs with this augmentation.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def dataset_of(argv):
    for i, a in enumerate(argv):
        if a == "--dataset" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--dataset="):
            return a.split("=", 1)[1]
    return None


def install():
    for m in ("flow.qat", "flow.train", "train_budget", "train_geo", "integer_reference.orig_pipeline"):
        assert m not in sys.modules, f"{m} imported before the HyRANK hooks"
    sys.path.insert(0, str(HERE))
    import dataloaders.eurosat as E
    import flow.data
    import hyrank
    oi, ol = E.info, E.load
    E.info = lambda ds: hyrank.info(ds) if ds.startswith("hyrank_") else oi(ds)
    E.load = lambda ds, device="cpu": hyrank.load(ds, device) if ds.startswith("hyrank_") else ol(ds, device)
    flow.data.augment = hyrank.augment_d4


def main():
    cmd, argv = sys.argv[1], sys.argv[2:]
    ds = dataset_of(argv)
    assert ds and ds.startswith("hyrank_"), f"hyrank_run.py serves HyRANK datasets only (got {ds})"
    install()
    import atexit
    import json
    import os
    import resource
    import time
    t0 = time.time()

    def usage():  # protocol §5.1: resource figures of every run (peak GPU memory, host RSS, wall time)
        import torch
        g = torch.cuda.max_memory_allocated() // 2 ** 20 if torch.cuda.is_available() else None
        print(json.dumps({"resource": {"peak_gpu_alloc_mib": g, "max_rss_mib": resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss // 1024, "wall_sec": round(time.time() - t0, 1)}}), flush=True)
    atexit.register(usage)
    satx = Path(os.environ["SATX_ROOT"])
    script = {"train": HERE / "train_budget.py",
              "pipe": Path(os.environ["SS_ROOT"]) / "software/integer_reference/orig_pipeline.py"}[cmd]
    sys.argv = [str(script)] + argv
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
