"""Read the eight OneSheet Bench windows with a Reader V5-format model, and score mixes of saved maps.

  python bench_v6.py read --bench DIR/data/bench --ckpt reader-v5.pt --out maps/v5
  python bench_v6.py mix  --bench DIR/data/bench --maps maps/v5 maps/r44 --weights 0.5 0.5

The Bench ships 17 layers; Reader V5 needs 21, so the outer layer is repeated twice on each side, the same for
every model compared here. Evaluation only: never train on these windows. Mixing is done in logits.
"""
import argparse
from pathlib import Path

import numpy as np

SCROLL = {"20260220213127": "0841", "20260220214732": "0841", "20260221022814": "0841", "w058": "1447", "w060": "1447",
          "ec_11_994172024_19_22": "0306B", "w074_retraced": "0306B", "z11_hand_strokes_v1": "0846B"}


def prob(a):
    return a.astype("f4") / {"uint16": 65535, "uint8": 255}.get(a.dtype.name, 1)


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def score(label, q, recall):
    ink, blank = np.sort(q[label == 2]), np.sort(q[label == 1])
    t = ink[len(ink) - int(np.ceil(recall * len(ink)))]
    auc = (np.searchsorted(blank, ink, "left") + np.searchsorted(blank, ink, "right")).mean() / 2 / len(blank)
    return 1 - np.searchsorted(blank, t, "left") / len(blank), auc


def main(a):
    if a.cmd == "read":
        from reader_v5.infer import read_slab
        from reader_v5.network import load_reader

        m = load_reader(a.ckpt, a.device)
        a.out.mkdir(parents=True, exist_ok=True)
        for s in SCROLL:
            ct = np.pad(np.load(a.bench / f"ct/{s}.npy"), ((2, 2), (0, 0), (0, 0)), mode="edge")
            ink, _ = read_slab(m, ct, batch_size=a.batch, device=a.device)
            np.save(a.out / f"{s}.npy", np.rint(np.clip(ink, 0, 1) * 65535).astype("u2"))
            print(s, flush=True)
        return
    w = a.weights or [1 / len(a.maps)] * len(a.maps)
    assert len(w) == len(a.maps)
    for r in (0.8, 0.875):
        per = {}
        for s, g in SCROLL.items():
            lab = np.load(a.bench / f"labels/{s}.npy")
            k = lab > 0
            z = sum(wi * logit(prob(np.load(d / f"{s}.npy")[k])) for wi, d in zip(w, a.maps))
            per.setdefault(g, []).append(score(lab[k], z, r))
        g = {k: np.mean(v, 0) for k, v in per.items()}
        m = np.mean(list(g.values()), 0)
        print(f"recall {r}: blank {m[0]:.4f}  AUC {m[1]:.4f}  ", {k: (round(float(v[0]), 4), round(float(v[1]), 4)) for k, v in g.items()})


P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
P.add_argument("cmd", choices=["read", "mix"])
P.add_argument("--bench", type=Path, required=True)
P.add_argument("--ckpt")
P.add_argument("--out", type=Path)
P.add_argument("--maps", nargs="*", type=Path)
P.add_argument("--weights", nargs="*", type=float)
P.add_argument("--batch", type=int, default=6)
P.add_argument("--device", default="cuda")
main(P.parse_args())
