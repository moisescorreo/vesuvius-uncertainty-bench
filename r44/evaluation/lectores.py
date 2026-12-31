"""Reader functions (17-layer ink readers): loading, layer window, tiles, Hann weights, robust_mad per tile. Extracted unedited, except for the model import."""

import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

R30 = HERE / "cache/r30"

CKD = R30 / "ckpt"

PESOS = {
    "reader-v3": dict(
        url="https://huggingface.co/domenicor046/reader-v3/resolve/"
            "aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
        sha="ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"),
    "argus-v3": dict(
        url="https://huggingface.co/ruiconte/argus-v3/resolve/"
            "0a61197da9e9c1188d2c6c7f286c03de4970eb9e/argus-v3.pth",
        sha="2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
}

LECTORES = {
    "reader-v3": CKD / "reader-v3.pth",
    "argus-v3": CKD / "argus-v3.pth",

}

def sha256(p, blk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(blk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def cargar_lector(nom, device):
    """Reconstruye la red como el runner oficial: config embebido, crop_size
    (no patch_size) define el tile; pesos 'ema_model' si existe, si no 'model'.
    Carga ESTRICTA (0 missing / 0 unexpected) y todo a float32."""
    import torch
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    f = LECTORES[nom]
    seguro = R30 in f.parents
    ck = torch.load(str(f), map_location="cpu", weights_only=seguro)
    cfg = dict(ck["config"])
    crop = [int(v) for v in cfg.get("crop_size", cfg["patch_size"])]
    cfg["crop_size"] = list(crop)
    cfg["patch_size"] = list(crop)
    sel = next(k for k in ("ema_model", "state_dict", "model_state_dict", "model")
               if isinstance(ck.get(k), dict))
    st = {k[7:] if k.startswith("module.") else k: v for k, v in ck[sel].items()}
    dt_orig = sorted({str(v.dtype) for v in st.values() if hasattr(v, "dtype")})
    st = {k: (v.float() if hasattr(v, "is_floating_point") and v.is_floating_point() else v)
          for k, v in st.items()}
    m = make_model(InkConfig.from_mapping(cfg))
    miss, unexp = m.load_state_dict(st, strict=False)
    assert not miss and not unexp, (nom, len(miss), len(unexp))
    m.eval().float().to(device)
    norm = cfg["image_normalization"]
    assert norm["mode"] == "robust_mad" and (norm["percentile_lower"], norm["percentile_upper"]) == (1.0, 99.0), norm
    info = dict(ckpt=str(f.relative_to(HERE)), pesos=sel, dtypes_orig=dt_orig,
                crop_size=crop, patch_size_cfg=ck["config"].get("patch_size"),
                norm=norm, step=ck.get("step"),
                pad_depth=(cfg.get("model_config") or {}).get("input_pad_depth_to"))
    return m, info

def capas(Z, depth, direccion, off=None):
    """select_layer_indices del runner: recorte central (start = Z//2 - depth//2)
    salvo que se pida off; 'reverse' invierte."""
    st = Z // 2 - depth // 2 if off is None else int(off)
    idx = np.arange(st, st + depth, dtype=np.int64)
    assert idx[0] >= 0 and idx[-1] < Z, (Z, depth, off)
    return idx[::-1].copy() if direccion == "reverse" else idx

def posiciones(n, P, S):
    if n <= P:
        return [0]
    ps = list(range(0, n - P + 1, max(1, S)))
    if ps[-1] != n - P:
        ps.append(n - P)
    return ps

def hann2d(P):
    import torch
    w = torch.outer(torch.hann_window(P, periodic=False, dtype=torch.float32),
                    torch.hann_window(P, periodic=False, dtype=torch.float32))
    w /= torch.clamp(w.max(), min=torch.finfo(w.dtype).eps)
    return torch.clamp(w, min=0.001).numpy()

_PCT_LO, _PCT_HI = 1.0, 99.0

def _pct_hist(vals, cnt, cum, n, q):
    """percentil 'linear' de NumPy sobre el multiconjunto (vals con cuentas)."""
    v = (n - 1) * q / 100.0
    j = int(np.floor(v))
    t = v - j
    a = vals[np.searchsorted(cum, j, side="left")]
    b = vals[np.searchsorted(cum, min(j + 1, n - 1), side="left")]
    d = b - a
    return float(b - d * (1 - t)) if t >= 0.5 else float(a + d * t)

def norm_robust_u8(blk):
    """robust_mad exacto (vc_reader Normalize('robust', 1, 99), clip=True) para un
    parche uint8, via histograma: identico a la ruta numpy de float32 salvo 1 ulp."""
    x = np.asarray(blk)
    n = x.size
    h = np.bincount(x.ravel(), minlength=256).astype(np.int64)
    vals = np.nonzero(h)[0].astype(np.float64)
    cnt = h[h > 0]
    cum = np.cumsum(cnt) - 1                          # ultimo rango de cada valor
    lo = _pct_hist(vals, cnt, cum, n, _PCT_LO)
    hi = _pct_hist(vals, cnt, cum, n, _PCT_HI)
    vc = np.clip(vals, lo, hi)
    # multiconjunto recortado (el orden se preserva al recortar)
    med = _pct_hist(vc, cnt, cum, n, 50.0)
    dev = np.abs(vc - med)
    o = np.argsort(dev, kind="stable")
    mad = _pct_hist(dev[o], cnt[o], np.cumsum(cnt[o]) - 1, n, 50.0)
    sc = 1.4826 * mad
    if not (np.isfinite(sc) and sc >= 1e-6):
        mean = float((vals * cnt).sum() / n)
        std = float(np.sqrt(((vals - mean) ** 2 * cnt).sum() / n))
        span = hi - lo
        sc = abs(std) if abs(std) >= 1e-6 else (abs(span) / 2 if abs(span) / 2 >= 1e-6 else 1.0)
    lut = ((np.clip(np.arange(256, dtype=np.float64), lo, hi) - med) / sc).astype(np.float32)
    return lut[x]

def norm_robust_ref(blk):
    """referencia numpy (copia de 100_ink9um_eval.normalize_robust)."""
    arr = np.asarray(blk, dtype=np.float32).copy()
    valid = arr.reshape(-1)
    std_pre = float(np.std(valid))
    lower = float(np.percentile(valid, 1.0))
    upper = float(np.percentile(valid, 99.0))
    np.clip(arr, lower, upper, out=arr)
    valid = arr.reshape(-1)
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    smad = 1.4826 * mad
    if not np.isfinite(smad) or smad < 1e-6:
        span = upper - lower
        cands = [abs(std_pre), abs(span) / 2.0]
        smad = next((c for c in cands if c >= 1e-6), 1.0)
    arr -= med
    arr /= smad
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr

def auc_u8(pred, gt, m):
    """AUC exacta (empates = 1/2) para pred uint8."""
    hp = np.bincount(pred[m & gt], minlength=256).astype(np.float64)
    hn = np.bincount(pred[m & ~gt], minlength=256).astype(np.float64)
    if hp.sum() == 0 or hn.sum() == 0:
        return float("nan")
    cn = np.cumsum(hn) - hn
    return float(((hp * cn).sum() + 0.5 * (hp * hn).sum()) / (hp.sum() * hn.sum()))

def auc_f(pred, gt, m):
    """AUC para mapas no uint8 (p.ej. promedio fwd+rev): cuantiza a 512 niveles."""
    q = np.clip(np.round(pred.astype(np.float32) * 2), 0, 511).astype(np.int64)
    hp = np.bincount(q[m & gt], minlength=512).astype(np.float64)
    hn = np.bincount(q[m & ~gt], minlength=512).astype(np.float64)
    cn = np.cumsum(hn) - hn
    return float(((hp * cn).sum() + 0.5 * (hp * hn).sum()) / (hp.sum() * hn.sum()))

def perm_fija(depth, semilla=185):
    rng = np.random.default_rng(semilla)
    while True:
        p = rng.permutation(depth)
        if (p != np.arange(depth)).all():
            return p
