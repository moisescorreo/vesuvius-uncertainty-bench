"""r40: utilidades comunes (implementacion independiente de r38).

Convenciones:
- Pila gruesa de un receptor: render vc_render_tifxyz (AppImage actual, bicubico, --flip-normals), n capas, offset de
  la capa i = i - (n-1)/2; + = hacia el eje (orden del atlas). La capa oficial k del SV publicado = capa k + (n-n_of)/2.
- Ventana del lector: 17 capas consecutivas de la pila, en orden de lectura (forward = indices ascendentes).
- Caras: recto (lado +, donde la malla oficial y la tinta etiquetada) y verso (lado -). Lado libre: recto -> +, verso -> -.
- Los lectores ink_9um (argus-v3, reader-v3, s43-20k, TRACE v3B) se cargan con cargar_lector() de 185 sin cambiarlo,
  y se leen con un bucle propio sobre recortes que reproduce inferir() de 185 (posiciones, Hann, robust_mad por tesela).
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

R40 = Path("work/r40_studio")
V185 = Path("work/herc/lectores.py")
EXT = R40 / "externos"
PY = "work/r31/venv_spiral/bin/python"


def mod(nombre, ruta):
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = m
    spec.loader.exec_module(m)
    return m


def m185():
    m = mod("v185", V185)
    m.LECTORES.setdefault("s43_020k_r40", R40 / "ckpt" / "hybrid_3d2d-seed43_step-020000.pth")
    m.LECTORES.setdefault("trace-v3B", EXT / "trace" / "v3B_best.pth")
    return m


def log(msg, f=None):
    s = f"{time.strftime('%H:%M:%S')} {msg}"
    print(s, flush=True)
    if f is not None:
        with open(f, "a") as fh:
            fh.write(s + "\n")


# ----------------------------------------------------------------- normalizacion robust_mad (parametros explicitos)

def params_robust_u8(x):
    """Mismos pasos que norm_robust_u8 de 185, pero devuelve (lo, hi, med, sc) para poder congelarlos."""
    m = m185()
    x = np.asarray(x)
    n = x.size
    h = np.bincount(x.ravel(), minlength=256).astype(np.int64)
    vals = np.nonzero(h)[0].astype(np.float64)
    cnt = h[h > 0]
    cum = np.cumsum(cnt) - 1
    lo = m._pct_hist(vals, cnt, cum, n, 1.0)
    hi = m._pct_hist(vals, cnt, cum, n, 99.0)
    vc = np.clip(vals, lo, hi)
    med = m._pct_hist(vc, cnt, cum, n, 50.0)
    dev = np.abs(vc - med)
    o = np.argsort(dev, kind="stable")
    mad = m._pct_hist(dev[o], cnt[o], np.cumsum(cnt[o]) - 1, n, 50.0)
    sc = 1.4826 * mad
    if not (np.isfinite(sc) and sc >= 1e-6):
        mean = float((vals * cnt).sum() / n)
        std = float(np.sqrt(((vals - mean) ** 2 * cnt).sum() / n))
        span = hi - lo
        sc = abs(std) if abs(std) >= 1e-6 else (abs(span) / 2 if abs(span) / 2 >= 1e-6 else 1.0)
    return (float(lo), float(hi), float(med), float(sc))


def lut_de(p):
    lo, hi, med, sc = p
    return ((np.clip(np.arange(256, dtype=np.float64), lo, hi) - med) / sc).astype(np.float32)


# ----------------------------------------------------------------- lectores ink_9um sobre recortes

class LectorInk9:
    """Lee listas de recortes (17, H, W) uint8 ya en orden de lectura. Reproduce inferir() de 185 en cada recorte
    (rejilla con origen en la esquina del recorte). Opciones por recorte: congelar = lista de parametros por tesela
    (de otra lectura) y perm = permutacion de capas."""

    def __init__(self, nombre, device="cuda", batch=24):
        import torch
        m = m185()
        f = Path(m.LECTORES[nombre])
        r30, here = m.R30, m.HERE
        if f.parent != m.CKD:
            m.R30 = f.parent          # => torch.load(weights_only=True)
            m.HERE = Path("work")
        try:
            self.model, self.info = m.cargar_lector(nombre, torch.device(device))
        finally:
            m.R30, m.HERE = r30, here
        self.nombre = nombre
        self.dev = torch.device(device)
        self.P = int(self.info["crop_size"][1])
        self.S = self.P // 2
        self.D = int(self.info["crop_size"][0])
        self.w = m.hann2d(self.P)
        self.batch = batch if self.P >= 256 else max(batch, 64)
        self.m = m

    def _lotes(self, recortes, congelar, params_out):
        """genera lotes (array normalizado, meta) armando las teselas a demanda."""
        m = self.m
        P, S = self.P, self.S
        buf, meta = [], []
        for ir, R in enumerate(recortes):
            assert R.shape[0] == self.D and R.dtype == np.uint8, R.shape
            H, W = R.shape[1:]
            it = 0
            for y0 in m.posiciones(H, P, S):
                for x0 in m.posiciones(W, P, S):
                    pat = np.zeros((self.D, P, P), np.uint8)
                    vh, vw = min(P, H - y0), min(P, W - x0)
                    pat[:, :vh, :vw] = R[:, y0:y0 + vh, x0:x0 + vw]
                    if not pat.any():
                        params_out[ir].append(None)
                        it += 1
                        continue
                    if congelar is not None and congelar[ir] is not None:
                        p = congelar[ir][it]
                    else:
                        p = params_robust_u8(pat)
                    params_out[ir].append(p)
                    buf.append(lut_de(p)[pat])
                    meta.append((ir, y0, x0, vh, vw))
                    it += 1
                    if len(buf) == self.batch:
                        yield np.stack(buf)[:, None], meta
                        buf, meta = [], []
        if buf:
            yield np.stack(buf)[:, None], meta

    def leer(self, recortes, congelar=None, devolver_params=False):
        import queue
        import threading
        import torch
        P = self.P
        params_out = [[] for _ in recortes]
        acc = [np.zeros(R.shape[1:], np.float32) for R in recortes]
        wt = [np.zeros(R.shape[1:], np.float32) for R in recortes]
        cola = queue.Queue(maxsize=3)

        def productor():
            try:
                for lote in self._lotes(recortes, congelar, params_out):
                    cola.put(lote)
            finally:
                cola.put(None)
        th = threading.Thread(target=productor, daemon=True)
        th.start()
        while True:
            lote = cola.get()
            if lote is None:
                break
            xb, meta = lote
            x = torch.from_numpy(xb).to(self.dev)
            with torch.inference_mode():
                out = self.model(x)
                lo = out["ink"] if isinstance(out, dict) else out
                if isinstance(lo, (list, tuple)):
                    lo = lo[0]
                pr = lo.float().sigmoid()
                if pr.shape[-2:] != (P, P):
                    pr = torch.nn.functional.interpolate(pr, size=(P, P), mode="bilinear", align_corners=False)
                pr = pr[:, 0].cpu().numpy()
            for i, (ir, y0, x0, vh, vw) in enumerate(meta):
                acc[ir][y0:y0 + vh, x0:x0 + vw] += pr[i][:vh, :vw] * self.w[:vh, :vw]
                wt[ir][y0:y0 + vh, x0:x0 + vw] += self.w[:vh, :vw]
        th.join()
        res = []
        for a, w in zip(acc, wt):
            p = np.zeros_like(a)
            np.divide(a, w, out=p, where=w > 1e-6)
            np.clip(p, 0, 1, out=p)
            res.append((p * 255).astype(np.uint8))
        return (res, params_out) if devolver_params else res


# ----------------------------------------------------------------- Hecate 9.6 y v8-in (codigo de sus autores, sin cambios)

def remuestrear(R, centro, n, um_src, um_obj):
    """R: (T, H, W) uint8 en orden de lectura. n planos a um_obj centrados en `centro` (indice float), xy a um_obj."""
    import cv2
    rz = um_obj / um_src
    pos = centro + (np.arange(n) - (n - 1) / 2.0) * rz
    assert pos.min() >= 0 and pos.max() <= R.shape[0] - 1, (pos.min(), pos.max(), R.shape)
    f = um_src / um_obj
    H, W = R.shape[1:]
    h2, w2 = int(round(H * f)), int(round(W * f))
    out = np.empty((n, h2, w2), np.uint8)
    for i, p in enumerate(pos):
        a = int(np.floor(p))
        b = min(a + 1, R.shape[0] - 1)
        t = p - a
        pl = (1 - t) * R[a].astype(np.float32) + t * R[b].astype(np.float32)
        pl = cv2.resize(pl, (w2, h2), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        out[i] = np.clip(np.rint(pl), 0, 255).astype(np.uint8)
    return out


class LectorHecate:
    def __init__(self, device="cuda", batch=128):
        import torch
        self.hm = mod("hecate_ext", EXT / "hecate" / "hecate.py")
        self.model = self.hm.load_model(str(EXT / "hecate" / "hecate_9.6um.pth"), torch.device(device))
        self.batch = batch
        self.nombre = "hecate-9.6"

    def leer(self, recortes, centros, um_src):
        import cv2
        res = []
        for R, c in zip(recortes, centros):
            V = remuestrear(R, c, 16, um_src, 9.6)
            out = np.zeros(V.shape[1:], np.uint8)
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                self.hm.predict(self.model, V, out, reverse=False, stride=None, batch_size=self.batch, precision="fp32")
            H, W = R.shape[1:]
            res.append(np.clip(np.rint(cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)),
                               0, 255).astype(np.uint8))
        return res


class LectorV8in:
    def __init__(self, device="cuda", batch=32):
        import struct
        import types
        import torch
        hh = types.ModuleType("huggingface_hub")

        class PyTorchModelHubMixin:
            def __init_subclass__(cls, **kw):
                super().__init_subclass__()
        hh.PyTorchModelHubMixin = PyTorchModelHubMixin
        sys.modules["huggingface_hub"] = hh
        sys.modules.setdefault("tifffile", types.ModuleType("tifffile"))
        pk = types.ModuleType("ink8um")
        pk.__path__ = [str(EXT / "v8in" / "ink8um")]
        sys.modules["ink8um"] = pk
        md = mod("ink8um.modeling", EXT / "v8in" / "ink8um" / "modeling.py")
        self.inf = mod("ink8um.inference", EXT / "v8in" / "ink8um" / "inference.py")
        self.cfg = json.loads((EXT / "v8in" / "config.json").read_text())
        model = md.InkDetector(**self.cfg)
        raw = (EXT / "v8in" / "model.safetensors").read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}
        st = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            st[k] = torch.from_numpy(np.frombuffer(raw[8 + n + a:8 + n + b], dtype=dt[v["dtype"]]).reshape(v["shape"]).copy())
        model.load_state_dict(st, strict=True)
        self.model = model.eval().to(device)
        self.device = device
        self.batch = batch
        self.nombre = "v8-in"

    def leer(self, recortes, centros, um_src, stride=21):
        import cv2
        res = []
        for R, c in zip(recortes, centros):
            V = remuestrear(R, c, self.cfg["in_depth"], um_src, 8.64)
            V = np.minimum(V, self.cfg["clip_max"])
            stack = np.ascontiguousarray(V.transpose(1, 2, 0))
            p = self.inf.predict_stack(self.model, stack, reverse=False, stride=stride, batch_size=self.batch,
                                       num_workers=0, device=self.device)
            H, W = R.shape[1:]
            res.append(np.clip(np.rint(cv2.resize((p * 255.0).astype(np.float32), (W, H),
                                                  interpolation=cv2.INTER_LINEAR)), 0, 255).astype(np.uint8))
        return res


# ----------------------------------------------------------------- CT: umbrales y caras

def picos(S, valid, paso=4):
    from scipy import ndimage as ndi
    v = S[:, ::paso, ::paso][:, valid[::paso, ::paso]]
    v = v[v > 0]
    h = np.bincount(v.ravel(), minlength=256).astype(np.float64)
    h[0] = 0
    hs = ndi.gaussian_filter1d(h, 2.5)
    pk = [i for i in range(3, 253) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0.003 * hs.sum()]
    aire = min(pk)
    papiro = max(pk)
    return dict(aire=int(aire), papiro=int(papiro), T25=aire + 0.25 * (papiro - aire), T40=aire + 0.40 * (papiro - aire),
                T55=aire + 0.55 * (papiro - aire), picos=[int(p) for p in pk])


def caras(S, offs, valid, B=16, busca=(-6.0, 2.5), cmin=10.0):
    """Caras recto (lado +) y verso (lado -) por bloque de B px a partir del perfil de CT medio del bloque.
    Pico de la hoja = maximo del perfil suavizado con offset en `busca`; cara = cruce a media altura entre el pico y el
    minimo de cada lado (dentro de 10 capas). Devuelve campos por pixel (offsets) suavizados y la calidad por bloque."""
    import cv2
    from scipy import ndimage as ndi
    L, H, W = S.shape
    nby, nbx = H // B, W // B
    prof = S[:, :nby * B, :nbx * B].astype(np.float32).reshape(L, nby, B, nbx, B).mean((2, 4))
    vb = valid[:nby * B, :nbx * B].reshape(nby, B, nbx, B).mean((1, 3)) >= 0.95
    prof = ndi.gaussian_filter1d(prof, 1.0, axis=0)
    fR = np.full((nby, nbx), np.nan, np.float32)
    fV = np.full((nby, nbx), np.nan, np.float32)
    ok = np.where((offs >= busca[0]) & (offs <= busca[1]))[0]
    for by, bx in zip(*np.nonzero(vb)):
        p = prof[:, by, bx]
        i = ok[np.argmax(p[ok])]
        if i in (ok[0], ok[-1]) and not (p[i] >= p[max(i - 1, 0)] and p[i] >= p[min(i + 1, L - 1)]):
            continue
        for lado, out in ((+1, fR), (-1, fV)):
            rng = np.arange(i + lado, i + lado * 11, lado)
            rng = rng[(rng >= 0) & (rng < L)]
            if rng.size < 3:
                continue
            mn = p[rng].min()
            if p[i] - mn < cmin:
                continue
            lvl = (p[i] + mn) / 2
            j = i
            while 0 <= j + lado < L and p[j + lado] > lvl:
                j += lado
            fr = (p[j] - lvl) / max(p[j] - p[j + lado], 1e-6)
            out[by, bx] = offs[j] + lado * fr
    def suave(c):
        f = np.isfinite(c)
        med = ndi.generic_filter(np.where(f, c, np.nan), np.nanmedian, size=3, mode="nearest")
        c2 = np.where(f & (np.abs(c - med) <= 3), c, np.nan)
        f2 = np.isfinite(c2)
        num = ndi.gaussian_filter(np.where(f2, c2, 0.0), 1.5)
        den = ndi.gaussian_filter(f2.astype(np.float64), 1.5)
        o = np.where(den > 0.05, num / np.maximum(den, 1e-9), np.nan)
        o = np.where(np.isfinite(o), o, np.nanmedian(o))
        up = cv2.resize(o.astype(np.float32), (nbx * B, nby * B), interpolation=cv2.INTER_LINEAR)
        full = np.full((H, W), np.nanmedian(o), np.float32)
        full[:nby * B, :nbx * B] = up
        return full
    return suave(fR), suave(fV), dict(fR=fR, fV=fV, vb=vb, frac_R=float(np.isfinite(fR)[vb].mean()),
                                      frac_V=float(np.isfinite(fV)[vb].mean()),
                                      med_R=float(np.nanmedian(fR)), med_V=float(np.nanmedian(fV)))


def cuantiles(S, valid, n=1001, paso=3):
    v = S[:, ::paso, ::paso][:, valid[::paso, ::paso]]
    v = v[v > 0]
    return np.percentile(v, np.linspace(0, 100, n))


def hist64(x):
    return np.bincount((np.asarray(x).ravel() >> 2), minlength=64).astype(np.uint32)
