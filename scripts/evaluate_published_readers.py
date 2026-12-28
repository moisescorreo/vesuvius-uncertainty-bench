#!/usr/bin/env python3
"""Score the ink maps published at 8.64 um / 116 keV against gold116.

    python scripts/evaluate_published_readers.py
    python scripts/evaluate_published_readers.py --out benchmark/data/published_readers_gold116.json

The frozen table in `ceiling_gold116.json` covers the checkpoints that were
public in August 2026. Newer models publish their inference in the Challenge's
own catalogue, so they can be scored with no GPU: download the map, average it
over the same 16 px cells, compute the AUC.

`mean_z` is recomputed here from the surface volumes (pyramid level 2, 21
central layers) purely as a check on the method: it should land within about
0.01 of the frozen table.

READ THE `unseen` COLUMN. Six of the eight segments, the clean-text holdout
included, are in the training labels of Reader V2/V3 (`reader-v2-labels`), and
Argus V3 and Reader V4 descend from that corpus. Only two segments are outside
the list, they are from the same scroll, and gold116 is itself model output. So
even `unseen` measures agreement with a label on familiar material.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from audit.provenance import load_catalogue, parse_scan_params  # noqa: E402
from rendering.render_tifxyz import S3, http_get  # noqa: E402

SAMPLE, UM, HOLDOUT, CELL = "PHerc0343P", 8.64, "20250511003658", 16
# gold116 segments absent from domenicor046/reader-v2-labels. The ink-sdk
# overlap registry (MIT, commit 74a8217) also counts six PHerc0343P segments.
UNSEEN = ("20250904233748", "20250905172054")
LEVEL = 2                         # surface-volume pyramid level, 4x coarser
COVERAGE = 0.9


def cells(a, k):
    h, w = a.shape[0] // k, a.shape[1] // k
    return a[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3))


def auc(score, positive):
    r, n = rankdata(score), int(positive.sum())
    return float((r[positive].sum() - n * (n + 1) / 2) / (n * (len(r) - n)))


def score_segment(seg, entry):
    import tifffile
    import zarr

    label = np.load(os.path.join(HERE, "labels", "gold116", f"{seg}.npz"))
    label = cells(label["label116"].astype(np.float32), CELL)
    maps, volume = {}, None
    for e in entry["data"]:
        path = e["origins"][0]["path"]
        if parse_scan_params(path)[0] != UM:
            continue
        if e["type"] == "layers-zarr":
            volume = path
        elif e["type"] == "ink-detection":
            tif = tifffile.imread(io.BytesIO(http_get(S3 + path)))
            maps[e["parameters"]["model_id"]] = cells(tif.astype(np.float32), CELL)

    sv = np.asarray(zarr.open(S3 + volume.rstrip("/") + f"/{LEVEL}", mode="r")[:])
    mid = sv.shape[0] // 2
    mean = sv[max(0, mid - 10):mid + 11].mean(0)
    k = CELL // 2 ** LEVEL
    maps["mean_z"] = cells(mean, k)
    cover = cells((mean > 0).astype(np.float32), k)

    h = min(m.shape[0] for m in [label, cover, *maps.values()])
    w = min(m.shape[1] for m in [label, cover, *maps.values()])
    ok = cover[:h, :w] >= COVERAGE
    pos = label[:h, :w][ok] >= 128
    return seg, {m: round(auc(a[:h, :w][ok], pos), 4) for m, a in maps.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cat = load_catalogue()
    entries = cat["samples"][SAMPLE]["segments"]
    segs = sorted(f[:-4] for f in os.listdir(os.path.join(HERE, "labels", "gold116"))
                  if f.endswith(".npz"))
    with ThreadPoolExecutor(4) as ex:
        per = dict(ex.map(lambda s: score_segment(s, entries[s]), segs))

    rows = []
    for m in sorted({m for r in per.values() for m in r}):
        v = [per[s][m] for s in segs if s != HOLDOUT and m in per[s]]
        rows.append({"model_id": m,
                     "name": (cat["models"].get(m) or {}).get("suffix", m),
                     "n": len(v), "auc": round(float(np.mean(v)), 4),
                     "auc_sd": round(float(np.std(v, ddof=1)), 4),
                     "auc_unseen": round(float(np.mean(
                         [per[s][m] for s in UNSEEN])), 4),
                     "holdout_auc": per[HOLDOUT].get(m)})
    rows.sort(key=lambda r: -r["auc_unseen"])

    print("PUBLISHED 8.64 um / 116 keV INK MAPS vs gold116 (agreement, not truth)")
    print(f"{'reader':<28} {'n':>2} {'AUC':>7} {'sd':>7} {'holdout':>8} "
          f"{'unseen(2)':>10}")
    print("-" * 67)
    for r in rows:
        print(f"{r['name']:<28} {r['n']:>2} {r['auc']:>7.4f} {r['auc_sd']:>7.4f} "
              f"{r['holdout_auc']:>8.4f} {r['auc_unseen']:>10.4f}")
    print("AUC and holdout include segments reader-v3/v4 and argus-v3 trained on; "
          "unseen does not.")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"label": "gold116, mean cell value >= 128", "cell_px": CELL,
                       "holdout": HOLDOUT, "unseen_segments": UNSEEN,
                       "aggregate": rows, "per_segment": per},
                      fh, indent=1)
            fh.write("\n")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
