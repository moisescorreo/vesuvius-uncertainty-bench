"""Line-rhythm test of an ink map on the largest fully covered rectangle.

    python scripts/judge_ink_map.py --mask mask.npy --ink probability.npy [...]

Maps and mask must share one pixel grid at 9.362 um. The judge scans all angles, so
it does not depend on the map being level. A claim needs verdict != "negative".
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scripts.evaluate_published_readers import cells  # noqa: E402
from validation import incoherence  # noqa: E402

CELL = 16
MM_PER_CELL = CELL * 9.362e-3


def largest_rectangle(ok):
    """(y0, y1, x0, x1) of the largest all-True rectangle of a boolean grid."""
    best, box, height = 0, (0, 0, 0, 0), np.zeros(ok.shape[1], int)
    for y, row in enumerate(ok):
        height = np.where(row, height + 1, 0)
        stack = []
        for x, h in enumerate([*height, 0]):
            start = x
            while stack and stack[-1][1] >= h:
                start, top = stack.pop()
                if top * (x - start) > best:
                    best = top * (x - start)
                    box = (y - top + 1, y + 1, start, x)
            stack.append((start, h))
    return tuple(int(v) for v in box)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--ink", required=True, nargs="+")
    ap.add_argument("--n-mos", type=int, default=199)
    ap.add_argument("--seed", type=int, default=1203)
    a = ap.parse_args()
    mask = (np.load(a.mask) > 0).astype("f4")
    ok = cells(mask, CELL) > 0.9
    y0, y1, x0, x1 = largest_rectangle(ok)
    for path in a.ink:
        ink = np.load(path).astype("f4")
        if ink.shape != mask.shape:
            raise SystemExit(f"{path}: shape {ink.shape} != mask {mask.shape}")
        r = incoherence.evaluate(cells(ink, CELL)[y0:y1, x0:x1], ok[y0:y1, x0:x1],
                                 mm_per_cell=MM_PER_CELL, n_perm=20,
                                 n_mos=a.n_mos, seed=a.seed)
        print(json.dumps({"ink": path,
                          "rect_mm": [round((y1 - y0) * MM_PER_CELL, 1),
                                      round((x1 - x0) * MM_PER_CELL, 1)],
                          "pct_over_0.5": round(float((ink[mask > 0] > .5).mean() * 100), 2),
                          **{k: r[k] for k in ("z_mos", "p_mos", "band_complete",
                                               "verdict")}}), flush=True)


if __name__ == "__main__":
    main()
