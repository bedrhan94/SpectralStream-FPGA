"""
Dataset acquisition with provenance (URL, version, license, checksums) into Satellite_Extension/01_Datasets/.

  scripts/satx fetch eurosat_rgb                 EuroSAT RGB v2 (Zenodo 7711810, 94.7 MB) + the published splits
  scripts/satx fetch eurosat_ms --inspect_remote  reads the MS zip's directory and one GeoTIFF over HTTP range
                                                  requests (a few MB) without downloading the 2.1 GB archive
  scripts/satx fetch eurosat_ms --allow_large     full MS download (2.1 GB; needs explicit authorization)
  scripts/satx fetch spectralearth               prints the manual steps (registration + EnMAP data license);
                                                  never downloads automatically

Splits: the train/val/test lists of Neumann et al. 2019, "In-domain representation learning for remote sensing"
(arXiv:1911.06721), as distributed by TorchGeo at a pinned Hugging Face commit; the same lists serve RGB and MS
(file names differ only in the extension), so datasets A and B share one split.
Completed downloads are not repeated: a file whose checksum already matches is kept.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

SATX = Path(os.environ["SATX_ROOT"])
DS = SATX / "01_Datasets"
UA = {"User-Agent": "satx-dataset-fetch/0.1 (research data download)"}
ZENODO = "https://zenodo.org/records/7711810/files/{}?download=1"
TG = "https://hf.co/datasets/torchgeo/eurosat/resolve/1ce6f1bfb56db63fd91b6ecc466ea67f2509774c/{}"
SOURCES = {
    "EuroSAT_RGB.zip": {"url": ZENODO.format("EuroSAT_RGB.zip"), "md5": "f46e308c4d50d4bf32fedad2d3d62f3b"},
    "EuroSAT_MS.zip": {"url": ZENODO.format("EuroSAT_MS.zip"), "md5": "091174add3c8e680a49244acf185b9f0"},
    "eurosat-train.txt": {"url": TG.format("eurosat-train.txt"),
                          "sha256": "1c1d2e855f95deee605a3d992f914d113fddbecf422ec61648057d029a37d695"},
    "eurosat-val.txt": {"url": TG.format("eurosat-val.txt"),
                        "sha256": "b385741f31daa9f1250cf1e1fe03adfab394e1172e0693df40141af004f60330"},
    "eurosat-test.txt": {"url": TG.format("eurosat-test.txt"),
                         "sha256": "cf37948894c12bd953930ff54ee9b7abf0b31478abb8d25fd2c6c721db74c592"},
}
EUROSAT_META = {
    "dataset": "EuroSAT", "version": "v2 (Zenodo record 7711810, DOI 10.5281/zenodo.7711810)",
    "license": "MIT (dataset); Sentinel-2 imagery under the Copernicus Sentinel data terms",
    "citation": ["Helber, Bischke, Dengel, Borth. EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use "
                 "and Land Cover Classification. IEEE JSTARS 12(7), 2019",
                 "Helber et al. Introducing EuroSAT. IGARSS 2018, 204-207"],
    "split_source": "Neumann et al. 2019, arXiv:1911.06721, lists from TorchGeo (torchgeo/datasets/eurosat.py, HF commit "
                    "1ce6f1bfb56db63fd91b6ecc466ea67f2509774c)",
}


def hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            md5.update(b)
            sha.update(b)
    return md5.hexdigest(), sha.hexdigest()


def verified(path, src):
    if not path.exists():
        return False
    md5, sha = hashes(path)
    return (src.get("md5") in (None, md5)) and (src.get("sha256") in (None, sha))


def download(name, dest_dir):
    src = SOURCES[name]
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / name
    if verified(path, src):
        print(f"{name}: present, checksum OK")
    else:
        tmp = path.with_suffix(path.suffix + ".part")
        t0 = time.time()
        with urllib.request.urlopen(urllib.request.Request(src["url"], headers=UA), timeout=120) as r, open(tmp, "wb") as f:
            while b := r.read(1 << 20):
                f.write(b)
        tmp.replace(path)
        if not verified(path, src):
            md5, sha = hashes(path)
            raise SystemExit(f"{name}: checksum mismatch (md5 {md5}, sha256 {sha}); expected {src}")
        print(f"{name}: downloaded {path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s, checksum OK")
    md5, sha = hashes(path)
    return {"file": str(path.relative_to(SATX)), "url": src["url"], "bytes": path.stat().st_size, "md5": md5,
            "sha256": sha, "expected": {k: v for k, v in src.items() if k != "url"},
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime))}


def write_provenance(name, entry):
    p = DS / "provenance" / f"{name}.json"
    p.write_text(json.dumps(entry, indent=1))
    print(f"provenance: {p.relative_to(SATX)}")


def fetch_rgb():
    raw = DS / "EuroSAT_RGB" / "raw"
    files = [download("EuroSAT_RGB.zip", raw)] + [download(f"eurosat-{s}.txt", DS / "manifests" / "splits")
                                                  for s in ("train", "val", "test")]
    ext = DS / "EuroSAT_RGB" / "extracted"
    marker = ext / ".extracted_ok"
    if not marker.exists():
        with zipfile.ZipFile(raw / "EuroSAT_RGB.zip") as z:
            for m in z.infolist():  # refuse absolute paths / parent references
                if m.filename.startswith("/") or ".." in Path(m.filename).parts:
                    raise SystemExit(f"unsafe zip member {m.filename}")
            z.extractall(ext)
        marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    n = sum(1 for _ in ext.rglob("*.jpg"))
    write_provenance("EuroSAT_RGB", {**EUROSAT_META, "variant": "RGB (B04, B03, B02 as 8-bit JPEG, 64x64)",
                                     "files": files, "extracted_dir": str(ext.relative_to(SATX)), "n_jpg": n})


class HTTPRangeFile(io.RawIOBase):
    """read-only seekable view of a remote file (HTTP Range requests); enough for zipfile's central directory"""

    def __init__(self, url):
        self.url, self.pos, self.requests, self.bytes = url, 0, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"}), timeout=60) as r:
            cr = r.headers.get("Content-Range")
            if r.status != 206 or not cr:
                raise OSError("server does not honour Range requests")
            self.size = int(cr.split("/")[-1])
            self.final_url = r.geturl()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.final_url, headers={**UA, "Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            b = r.read()
        self.pos += len(b)
        self.requests += 1
        self.bytes += len(b)
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)


def inspect_ms_remote():
    import numpy as np
    import tifffile
    rf = HTTPRangeFile(SOURCES["EuroSAT_MS.zip"]["url"])
    with zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 16)) as z:
        infos = [i for i in z.infolist() if i.filename.lower().endswith(".tif")]
        per_class = {}
        for i in infos:
            c = Path(i.filename).parent.name
            per_class[c] = per_class.get(c, 0) + 1
        samples = {}
        for c in sorted(per_class):  # one GeoTIFF per class
            i = next(x for x in infos if Path(x.filename).parent.name == c)
            a = tifffile.imread(io.BytesIO(z.read(i)))
            samples[c] = {"member": i.filename, "shape": list(a.shape), "dtype": str(a.dtype),
                          "min": int(a.min()), "max": int(a.max()),
                          "band_means": [round(float(v), 1) for v in a.reshape(-1, a.shape[-1]).mean(0)]}
        rep = {"url": SOURCES["EuroSAT_MS.zip"]["url"], "zip_bytes": rf.size, "n_tif": len(infos),
               "per_class": per_class, "uncompressed_bytes": sum(i.file_size for i in infos),
               "example_members": [i.filename for i in infos[:3]], "samples": samples,
               "http_requests": rf.requests, "bytes_transferred": rf.bytes,
               "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = SATX / "00_Audit" / "feasibility" / "eurosat_ms_remote_inspection.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=1))
    s = next(iter(samples.values()))
    print("sample:", s["member"], s["shape"], s["dtype"], s["min"], s["max"])
    print(f"written: {out.relative_to(SATX)}")


SPECTRALEARTH_STEPS = """SpectralEarth is not downloaded automatically (not authorized; registration + license needed).
Manual steps, when authorized:
  1. Create an account at the DLR EOC Geoservice (https://geoservice.dlr.de) and accept the
     "License agreement on the use of EnMAP data" (EnMAP-Data_License_v1_1.pdf, linked from
     https://geoservice.dlr.de/web/datasets/enmap_spectralearth). Record the license version in
     01_Datasets/provenance/SpectralEarth.json.
  2. From https://download.geoservice.dlr.de/ENMAP/files/SPECTRAL_EARTH download ONLY the labeled downstream
     subset chosen in EXECUTION_PLAN.md (candidate: EnMAP-CORINE, multi-label, 19 classes, 11,000 patches,
     128x128x202), never the 3.3 TB unlabeled archive. Check free space on C: first (scripts/satx env).
  3. Place the files under 01_Datasets/SpectralEarth/raw/ and run the (future) prepare step, which records
     checksums, the official split and the band list.
Note: the DLR page says the data set was replaced by a slightly updated version on 25 Sep 2025."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["eurosat_rgb", "eurosat_ms", "spectralearth"])
    p.add_argument("--inspect_remote", action="store_true")
    p.add_argument("--allow_large", action="store_true")
    a = p.parse_args()
    if a.dataset == "eurosat_rgb":
        fetch_rgb()
    elif a.dataset == "eurosat_ms":
        if a.inspect_remote:
            inspect_ms_remote()
        elif a.allow_large:
            files = [download("EuroSAT_MS.zip", DS / "EuroSAT_Multispectral" / "raw")]
            write_provenance("EuroSAT_MS", {**EUROSAT_META, "variant": "MS (13 Sentinel-2 bands, GeoTIFF, 64x64)",
                                            "files": files})
        else:
            raise SystemExit("eurosat_ms: full download is 2.1 GB; pass --allow_large once authorized "
                             "(or --inspect_remote for a lightweight check)")
    else:
        print(SPECTRALEARTH_STEPS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
