"""
R4 E6: labels-only feasibility of a large-window real-HSI classification task (protocol 03, E6; rules registered
before the label file was read). Reads only the reference map (no spectra), with numpy (no code from the download).

  e6_feasibility.py --gt <ground truth .bsq> --hdr <its .hdr> --out results/e6/feasibility_<name>.json

Rules: windows s in {64, 128} on a non-overlapping grid (stride s); L1 centre pixel (labelled centre); L2 dominant class
(labelled coverage >= 50 %, purity >= 80 %). Independent regions: 8-connected equal-label polygons. A class is eligible
with >= 6 distinct polygons and >= 6 qualifying windows; the task is defensible for (rule, s) with >= 5 eligible
classes and >= 200 qualifying windows in eligible classes.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import ndimage


def header(path):
    t = Path(path).read_text(errors="replace")
    get = lambda k: re.search(rf"^\s*{k}\s*=\s*(\S+)", t, re.M | re.I).group(1)  # noqa: E731
    return {"samples": int(get("samples")), "lines": int(get("lines")), "bands": int(get("bands")),
            "data_type": int(get("data type")), "byte_order": int(get("byte order")) if re.search("byte order", t, re.I) else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--hdr", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    h = header(a.hdr)
    dt = {1: np.uint8, 2: np.int16, 12: np.uint16}[h["data_type"]]
    gt = np.fromfile(a.gt, dtype=dt).astype(np.int64)
    assert h["bands"] == 1 and gt.size == h["lines"] * h["samples"], (h, gt.size)
    gt = gt.reshape(h["lines"], h["samples"])
    classes = [int(c) for c in np.unique(gt) if c > 0]
    comp = np.full(gt.shape, -1, np.int64)
    nxt = 0
    for c in classes:
        lab, n = ndimage.label(gt == c, structure=np.ones((3, 3)))
        comp[lab > 0] = lab[lab > 0] - 1 + nxt
        nxt += n
    out = {"header": h, "classes": classes, "labelled_pixels": int((gt > 0).sum()),
           "labelled_fraction": float((gt > 0).mean()), "polygons_total": int(nxt),
           "polygons_per_class": {c: int(len(np.unique(comp[gt == c]))) for c in classes}, "results": {}}
    H, W = gt.shape
    for s in (64, 128):
        for rule in ("L1_centre", "L2_dominant"):
            per = {c: {"windows": 0, "polygons": set()} for c in classes}
            nwin = 0
            for y0 in range(0, H - s + 1, s):
                for x0 in range(0, W - s + 1, s):
                    nwin += 1
                    g = gt[y0:y0 + s, x0:x0 + s]
                    cm = comp[y0:y0 + s, x0:x0 + s]
                    if rule == "L1_centre":
                        c = int(g[s // 2, s // 2])
                        if c == 0:
                            continue
                        per[c]["windows"] += 1
                        per[c]["polygons"].add(int(cm[s // 2, s // 2]))
                    else:
                        lab = g[g > 0]
                        if lab.size < 0.5 * s * s:
                            continue
                        vals, cnt = np.unique(lab, return_counts=True)
                        k = int(cnt.argmax())
                        if cnt[k] < 0.8 * lab.size:
                            continue
                        c = int(vals[k])
                        per[c]["windows"] += 1
                        per[c]["polygons"].update(int(v) for v in np.unique(cm[g == c]))
            elig = [c for c in classes if len(per[c]["polygons"]) >= 6 and per[c]["windows"] >= 6]
            nq = sum(per[c]["windows"] for c in elig)
            out["results"][f"{rule}_s{s}"] = {
                "grid_windows": nwin, "qualifying_windows": sum(v["windows"] for v in per.values()),
                "per_class": {c: {"windows": v["windows"], "polygons": len(v["polygons"])} for c, v in per.items()},
                "eligible_classes": elig, "windows_in_eligible": nq,
                "defensible": len(elig) >= 5 and nq >= 200}
    out["any_defensible"] = any(r["defensible"] for r in out["results"].values())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_class"} for k, v in out["results"].items()}, indent=1))
    print("any_defensible", out["any_defensible"])


if __name__ == "__main__":
    main()
