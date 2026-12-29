"""Read a flattened surface volume with an r44/r45 ink reader.

  python read_volume.py WEIGHTS.pth VOLUME OUT.npy [--center N] [--reverse] [--batch 8] [--device cuda]

VOLUME: OME-Zarr (level 0 is used) or .npy, uint8 (layers, height, width), about 8 to 9.4 um per voxel.
Reads the 17 layers around --center (default: layers // 2), 384 px tiles, half overlap, Hann blending, robust_mad per tile.
OUT: uint8 map, trunc(255 * probability). The probability is not calibrated: pick the threshold on labelled ink.
Needs the `vesuvius` package of ScrollPrize/villa (see requirements.txt)."""
import argparse
import numpy as np
import torch
from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.model import make_model


def positions(n, tile, step):
    p = list(range(0, max(1, n - tile + 1), step))
    return p if n <= tile or p[-1] == n - tile else p + [n - tile]


def normalise(tile):
    x = tile.astype(np.float32)
    lo, hi = np.percentile(x, [1.0, 99.0])
    std = float(x.std())
    x = np.clip(x, lo, hi)
    med = np.median(x)
    scale = 1.4826 * np.median(np.abs(x - med))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = next((c for c in (abs(std), abs(hi - lo) / 2) if c >= 1e-6), 1.0)
    return ((x - med) / scale).astype(np.float32)


def load(weights, device):
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model = make_model(InkConfig.from_mapping(ck["config"]))
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}, strict=True)
    return model.eval().to(device)


def read(model, vol, device, batch=8, tile=384):
    _, H, W = vol.shape
    acc, wt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    h = torch.hann_window(tile, periodic=False)
    w = torch.outer(h, h)
    w = torch.clamp(w / w.max(), min=1e-3).numpy()
    pos = [(y, x) for y in positions(H, tile, tile // 2) for x in positions(W, tile, tile // 2)
           if vol[:, y:y + tile, x:x + tile].any()]
    for i in range(0, len(pos), batch):
        tiles = []
        for y, x in pos[i:i + batch]:
            t = np.zeros((vol.shape[0], tile, tile), np.uint8)
            s = vol[:, y:y + tile, x:x + tile]
            t[:, :s.shape[1], :s.shape[2]] = s
            tiles.append(normalise(t))
        with torch.inference_mode():
            o = model(torch.from_numpy(np.stack(tiles)[:, None]).to(device))
        o = o["ink"] if isinstance(o, dict) else o
        o = o[0] if isinstance(o, (list, tuple)) else o
        p = torch.sigmoid(o.float()).reshape(len(tiles), -1, tile, tile)[:, 0].cpu().numpy()
        for (y, x), q in zip(pos[i:i + batch], p):
            a, b = min(tile, H - y), min(tile, W - x)
            acc[y:y + a, x:x + b] += q[:a, :b] * w[:a, :b]
            wt[y:y + a, x:x + b] += w[:a, :b]
    m = np.divide(acc, wt, out=np.zeros_like(acc), where=wt > 1e-6)
    return (np.clip(m, 0, 1) * 255).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights"); ap.add_argument("volume"); ap.add_argument("out")
    ap.add_argument("--center", type=int); ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.volume.endswith(".npy"):
        v = np.load(a.volume, mmap_mode="r")
    else:
        import zarr
        v = zarr.open(a.volume, mode="r")["0"]
    c = v.shape[0] // 2 if a.center is None else a.center
    assert v.dtype == np.uint8 and c - 8 >= 0 and c + 9 <= v.shape[0], (v.dtype, v.shape, c)
    v = np.asarray(v[c - 8:c + 9])
    m = read(load(a.weights, a.device), np.ascontiguousarray(v[::-1] if a.reverse else v), a.device, a.batch)
    np.save(a.out, m)
    print(a.out, m.shape, "share >= 128:", round(float((m >= 128).mean()), 4))
