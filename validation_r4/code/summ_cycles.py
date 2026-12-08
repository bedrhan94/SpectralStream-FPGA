"""Summary tables from results/cycles/runs.csv (post-hoc presentation of the registered E2 / E3 evaluation)."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

R4 = Path(os.environ["R4_ROOT"])
rows = list(csv.DictReader(open(R4 / "results/cycles/runs.csv")))
for r in rows:
    for k in ("rel", "rho", "meas", "pred", "src_max_queue", "words"):
        r[k] = float(r[k]) if r[k] not in ("", "None") else None
out = ["## E2: relative error (pred − meas) / meas by pattern class and offered rate (6 workloads)", "",
       "| Class | rho | n | max abs % | mean % | over / under | median source queue (words) |", "|---|---|---|---|---|---|---|"]
g = defaultdict(list)
for r in rows:
    if r["run"].startswith("e2_"):
        g[(r["class"], r["rho"])].append(r)
for (c, rho), rr in sorted(g.items()):
    rel = [x["rel"] for x in rr]
    q = sorted(x["src_max_queue"] for x in rr)
    out.append(f"| {c} | {rho} | {len(rr)} | {100 * max(abs(v) for v in rel):.3f} | {100 * sum(rel) / len(rel):+.3f} | "
               f"{sum(v > 0 for v in rel)} / {sum(v < 0 for v in rel)} | {q[len(q) // 2]:.0f} |")
pr = [r for r in rows if r["post_restart"] == "True"]
out += ["", f"## Restart latency: {len(pr)} first frames after a mid-frame abort", "",
        f"- exact: {sum(1 for r in pr if r['rel'] == 0)}; longer than the idle-start prediction: "
        f"{sum(1 for r in pr if r['rel'] < 0)}; max excess {100 * max(-r['rel'] for r in pr):.2f} %; "
        f"max extra cycles {max(r['meas'] - r['pred'] for r in pr):.0f}"]
e3 = json.loads((R4 / "results/cycles/cycles_eval.json").read_text())["e3"]
out += ["", "## E3: single (D) vs double (E) buffer, measured and predicted", "",
        "| Workload | run | D cycles | E cycles | D/E measured | D/E predicted | D rel err % | E rel err % | src queue D / E |",
        "|---|---|---|---|---|---|---|---|---|"]
for w, runs in sorted(e3.items()):
    for run, v in sorted(runs.items()):
        if "meas_D" in v:
            out.append(f"| {w} | {run} | {v['meas_D']} | {v['meas_E']} | {v['meas_ratio_D_over_E']:.4f} | {v['pred_ratio']:.4f} | "
                       f"{100 * v['rel_err_D']:+.2f} | {100 * v['rel_err_E']:+.2f} | {v['src_max_queue_D']} / {v['src_max_queue_E']} |")
        if "meas_C" in v and run == "clean":
            out.append(f"| {w} | clean, arm C | {v['meas_C']} (pred {v['pred_C']:.0f}) | | | | | | |")
(R4 / "results/cycles/summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
