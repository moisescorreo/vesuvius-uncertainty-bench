"""r44, cadena de evaluacion (Mac A): utilidades comunes.

No modifica r32, 185, fase0, r40 ni r38: los importa como modulos o copia aqui lo que necesita.
- Lectura Core ML de recortes = LectorCoreML de fase0/scripts/f0_comun.py (mismo contrato: teselas de 384, paso
  192 desde la esquina del recorte, robust_mad por tesela, Hann, uint8 = trunc(p * 255)), pero con el paquete
  pasado por ruta (los de r44 viven en cache/r44_train/eval/pkg/).
- Metricas desde histogramas de 256 niveles = met_hist de fase0/scripts/f0_val.py (copia literal).
"""
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERC = Path(__file__).resolve().parents[3]            # ~/Projects/herculaneum
R44 = HERC / "cache/r44_train"
EVAL = R44 / "eval"
TABLAS = R44 / "tablas"
R40V = R44 / "r40v"                                   # copia local de r40 vast/{datos,res} (solo validacion)
R38V = R44 / "r38v"                                   # copia local de r38 pilas_int/lect (vueltas A y C)
F0 = HERC / "cache/r42_plan_entrenamiento/fase0"      # referencia de fase 0 (solo lectura)
CKPT_TRAIN = R44 / "ckpt"                             # checkpoints del entrenador (copias, se borran al exportar)
CKPT_EXP = EVAL / "ckpt"                              # checkpoints delgados exportados
PKG = EVAL / "pkg"
P_TESELA, P_PASO, P_PROF = 384, 192, 17
UNIDAD = "CPU_AND_GPU"
MEM_MIN = 20


def mod(nombre, ruta):
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = m
    spec.loader.exec_module(m)
    return m


def m185():
    """mismo modulo que usa fase 0 para la tuberia (hann2d, posiciones, norm_robust_u8, perm_fija)."""
    return mod("v185c", Path(__file__).with_name("lectores.py"))


def r185():
    """lectores.py (cargar_lector, posiciones, hann2d, norm_robust_u8)."""
    return m185()


def ruta_ckpt(nombre):
    return CKPT_EXP / f"{nombre}.pth"


def registrar(nombre):
    """registra el checkpoint delgado en LECTORES de 185 (las dos copias del modulo) en tiempo de ejecucion."""
    f = ruta_ckpt(nombre)
    assert f.exists(), f"no existe {f}: corre antes 'exportar'"
    r185().LECTORES[nombre] = f
    m185().LECTORES[nombre] = f
    return f


def nombre_pkg(nombre):
    return f"{nombre}_stem2d_todo_b1_fp16.mlpackage"


def ruta_pkg(nombre):
    return PKG / nombre_pkg(nombre)


# ------------------------------------------------------------------ registro, memoria, cerrojo
_LOG = [None]


def poner_log(p):
    _LOG[0] = Path(p)
    Path(p).parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    s = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(s, flush=True)
    if _LOG[0] is not None:
        with open(_LOG[0], "a") as fh:
            fh.write(s + "\n")


def mem_libre():
    try:
        o = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"free percentage:\s*(\d+)%", o)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def carga():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except Exception:
        return None


def guardia_memoria(minimo=MEM_MIN, cada=15):
    """aborta el proceso (codigo 3, sin escribir salidas a medias) si la memoria libre baja de `minimo` %."""
    def bucle():
        while True:
            lib = mem_libre()
            if lib is not None and lib < minimo:
                log(f"ALTO: memoria libre {lib}% < {minimo}%: se aborta el proceso (codigo 3)")
                os._exit(3)
            time.sleep(cada)
    threading.Thread(target=bucle, daemon=True).start()


class Cerrojo:
    """un solo proceso pesado de r44 a la vez en esta maquina (flock sobre eval/.pesado.lock)."""

    def __init__(self, que):
        self.que = que
        self.fh = None

    def __enter__(self):
        EVAL.mkdir(parents=True, exist_ok=True)
        self.fh = open(EVAL / ".pesado.lock", "a+")
        try:
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f"{self.que}: esperando el cerrojo (otro proceso pesado de r44 en curso)")
            fcntl.flock(self.fh, fcntl.LOCK_EX)
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(f"{os.getpid()} {self.que} {time.strftime('%H:%M:%S')}\n")
        self.fh.flush()
        return self

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def sha256_archivo(p, blk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(blk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_pesos(sd):
    """huella canonica de un state_dict: claves ordenadas, dtype, forma y bytes de cada tensor."""
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        a = v.detach().cpu().contiguous().numpy() if hasattr(v, "detach") else np.asarray(v)
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(tuple(a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def guardar_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    tmp.replace(p)


def anexar_jsonl(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as h:
        h.write(json.dumps(d, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")


def savez(p, **kw):
    """np.savez_compressed atomico."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **kw)
    tmp.replace(p)


def du_bytes(p):
    tot = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try:
                tot += os.lstat(os.path.join(r, f)).st_size
            except OSError:
                pass
    return tot


# ------------------------------------------------------------------ lectura Core ML (= f0_comun.LectorCoreML)
class LectorCoreML:
    def __init__(self, pkg, unidad=UNIDAD):
        self.m = m185()
        self.run = r32().RunnerCoreML(Path(pkg), unidad)
        self.P, self.S, self.D = P_TESELA, P_PASO, P_PROF
        self.w = self.m.hann2d(self.P)
        self.pkg = str(pkg)
        self.n_teselas = 0

    def leer(self, recortes, lote=8):
        m, P, S = self.m, self.P, self.S
        res = []
        for R in recortes:
            assert R.shape[0] == self.D and R.dtype == np.uint8, (R.shape, R.dtype)
            H, W = R.shape[1:]
            acc = np.zeros((H, W), np.float32)
            wt = np.zeros((H, W), np.float32)
            pats, meta = [], []

            def vaciar():
                if not pats:
                    return
                x = np.stack(pats)[:, None].astype(np.float32)
                lo = self.run.logits(x)
                lo = lo.reshape(lo.shape[0], -1, lo.shape[-2], lo.shape[-1])[:, 0]
                pr = 1.0 / (1.0 + np.exp(-lo.astype(np.float32)))
                for i, (y0, x0, vh, vw) in enumerate(meta):
                    acc[y0:y0 + vh, x0:x0 + vw] += pr[i][:vh, :vw] * self.w[:vh, :vw]
                    wt[y0:y0 + vh, x0:x0 + vw] += self.w[:vh, :vw]
                self.n_teselas += len(pats)
                pats.clear()
                meta.clear()

            for y0 in m.posiciones(H, P, S):
                for x0 in m.posiciones(W, P, S):
                    pat = np.zeros((self.D, P, P), np.uint8)
                    vh, vw = min(P, H - y0), min(P, W - x0)
                    pat[:, :vh, :vw] = R[:, y0:y0 + vh, x0:x0 + vw]
                    if not pat.any():
                        continue
                    pats.append(m.norm_robust_u8(pat))
                    meta.append((y0, x0, vh, vw))
                    if len(pats) == lote:
                        vaciar()
            vaciar()
            p = np.zeros_like(acc)
            np.divide(acc, wt, out=p, where=wt > 1e-6)
            np.clip(p, 0, 1, out=p)
            res.append((p * 255).astype(np.uint8))
        return res


# ------------------------------------------------------------------ metricas (= f0_val.met_hist, copia literal)
def met_hist(hp, hn):
    P, N = hp.sum(), hn.sum()
    tp = hp[::-1].cumsum()[::-1]           # tp[t] = #pos >= t
    fp = hn[::-1].cumsum()[::-1]
    neg_below = np.concatenate([[0], hn.cumsum()[:-1]])
    auc = float((hp * (neg_below + 0.5 * hn)).sum() / (P * N))
    rec = tp / P
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    rec_next = np.concatenate([rec[1:], [0.0]])
    ap = float(((rec - rec_next) * prec).sum())
    ok = np.nonzero(rec >= 0.80)[0]
    t80 = int(ok.max())
    return dict(auc=auc, ap=ap, t80=t80, m2=float(fp[t80] / N), rec_t80=float(rec[t80]),
                f128_tinta=float(tp[128] / P), f128_sintinta=float(fp[128] / N))


def hist(x):
    return np.bincount(np.asarray(x).ravel(), minlength=256).astype(np.int64)


def f_ge(h, t):
    """fraccion de pixeles >= t a partir de un histograma de 256 niveles (nan si vacio)."""
    h = np.asarray(h)
    n = h.sum(-1)
    return np.where(n > 0, h[..., int(t):].sum(-1) / np.maximum(n, 1), np.nan)


def ic(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def tau_m(hp, objetivo=0.875):
    """PREREG 4: mayor nivel t con fraccion de tinta supervisada >= t que sea >= objetivo."""
    P = hp.sum()
    tp = hp[::-1].cumsum()[::-1]
    ok = np.nonzero(tp / P >= objetivo)[0]
    return int(ok.max())
