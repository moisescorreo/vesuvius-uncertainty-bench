"""November's r44 evaluation (r44_eval.py, r44_iny.py, r44_metricas.py, unedited) run with PyTorch/CUDA instead of Core ML.
Only the network call is replaced: tiling, normalisation, blending, sites, templates and metrics are November's functions.
  python ev_torch.py exportar <trainer_or_base.pth> <name>     thin 17x384x384 checkpoint (EMA), as November
  python ev_torch.py completa <name> [parts]                   iny,region,w053,1203
  python ev_torch.py metricas <name>... | comparar <name> <argus-v3|reader-v3>
  python ev_torch.py bench <name>                              OneSheet Bench maps -> bench/<name>/<sid>.npy
<name> may also be 'studio' or 'v5' (their own layer windows; no layer-permutation control)."""
import sys, os, types, json, time, argparse
from pathlib import Path
import numpy as np
RA = Path("work/r44_eval"); H = RA/"herc"; BN = Path("work/bench/onesheet-bench")
sys.path.insert(0, str(H/"cache/r44_train/scripts")); sys.dont_write_bytecode = True
import r44_ev_comun as F
_185 = None
def r185():
    global _185
    if _185 is None:
        _185 = F.mod("v185torch", Path(__file__).with_name("lectores.py"))
        _185.HERE, _185.R30 = Path("work"), F.EVAL      # thin checkpoints live here (loaded with weights_only)
    return _185
F.r185 = r185
class RunnerTorch:
    def __init__(self, nombre):
        import torch, contextlib, io
        self.t = torch
        F.registrar(nombre)
        with contextlib.redirect_stdout(io.StringIO()): self.m, self.info = r185().cargar_lector(nombre, torch.device("cuda"))
        assert list(self.info["crop_size"]) == [17, 384, 384], self.info
    def __call__(self, x):
        with self.t.inference_mode():
            o = self.m(x.to("cuda")); o = o["ink"] if isinstance(o, dict) else o
            return (o[0] if isinstance(o, (list, tuple)) else o).float()
    def logits(self, x): return self(self.t.from_numpy(x)).cpu().numpy()
class LectorTorch(F.LectorCoreML):
    def __init__(self, nombre):
        self.m = F.m185(); self.run = RunnerTorch(nombre); self.P, self.S, self.D = F.P_TESELA, F.P_PASO, F.P_PROF
        self.w = self.m.hann2d(self.P); self.n_teselas = 0
class LectorAjeno:
    """Studio or Reader V5 behind the same .leer(); layer windows are set in ajustar()."""
    run = None
    def __init__(self, n):
        self.n, self.n_teselas = n, 0; sys.path.insert(0, "work/r40_studio/scripts")
        if n == "v5":
            from lector_v5 import LectorV5; self.L = LectorV5(4); self.f = self.L.leer
        else:
            from lector_studio import LectorStudio; self.L = LectorStudio(); self.f = self.L.leer16
    def leer(self, rec, lote=8): return self.f([np.ascontiguousarray(r) for r in rec])
def ajustar(n):
    import r44_iny as I, r44_eval as E
    if n not in ("studio", "v5"): return I.TODAS, ["a", "b", "c", "a_perm"]
    lo, hi = (-10, 11) if n == "v5" else (-7, 9)       # Studio: c-7..c+8 whatever the reading order; V5: 21 layers around c
    def ventana_de(self, St, cen, l0, cfg):
        s = self.ven[cfg][1]; idx = np.clip(np.arange(cen+lo, cen+hi)-l0, 0, St.shape[0]-1); return np.ascontiguousarray(St[idx[::s]])
    def ventana_region(S, ven, cfg):
        c, s = ven[cfg]; idx = np.clip(np.arange(c+lo, c+hi), 0, S.shape[0]-1); return np.ascontiguousarray(np.asarray(S[idx[::s]]))
    I.Inyector.ventana_de = ventana_de; E.ventana_region = ventana_region
    return {k: tuple(c for c in v if not c.endswith("_perm")) for k, v in I.TODAS.items()}, ["a", "b", "c"]
def main():
    c, a = sys.argv[1], sys.argv[2:]
    import r44_eval as E
    if c == "exportar": E.cmd_exportar(argparse.Namespace(ckpt=a[0], nombre=a[1], pesos="ema")); return
    if c == "metricas": E.cmd_metricas(argparse.Namespace(nombres=a)); return
    if c == "comparar": E.cmd_comparar(argparse.Namespace(nombre=a[0], ref=a[1])); return
    n = a[0]; conds, cfgs = ajustar(n); L = LectorAjeno(n) if n in ("studio", "v5") else LectorTorch(n)
    if c == "bench":
        O = RA/"bench"/n; O.mkdir(parents=True, exist_ok=True)
        for f in sorted((BN/"data/bench/ct").glob("*.npy")):
            if (O/f.name).exists(): continue
            t = time.time(); x = np.load(f); assert x.shape[0] == 17
            if n == "v5": x = np.pad(x, ((2, 2), (0, 0), (0, 0)), mode="edge")
            if n == "studio": x = x[1:]
            if n in ("studio", "v5"): mp = L.leer([x])[0]
            else: mp = prob16(L, x)
            np.save(O/f.name, mp); print(n, f.name, x.shape, round(time.time()-t, 1), "s", flush=True)
        return
    D = F.EVAL/"completa"/n; D.mkdir(parents=True, exist_ok=True); F.poner_log(F.EVAL/"logs"/f"completa_{n}.log")
    o0 = E._w053_region
    def cache(l, *k):
        p = RA/"w053_cache"/("_".join(map(str, (l,)+k))+".npy"); p.parent.mkdir(exist_ok=True)
        if not p.exists(): np.save(p, o0(l, *k))
        return np.load(p)
    E._w053_region = cache
    for p in (a[1].split(",") if len(a) > 1 else ["iny", "region", "w053", "1203"]):
        f = D/f"{p}.npz"
        if f.exists() or (L.run is None and p in ("w053", "1203")): continue
        t = time.time()
        if p == "iny":
            s = E.leer_sitios(L, E.CLAVE_VAL, E.BANDA_VAL, conds, guardar_mapas=True)
            F.savez(f, sit_H=s["H"], sit_claves=json.dumps(s["claves"]), cov=json.dumps(s["cov"]), info=json.dumps(dict(inyeccion=s["info"])), **s["mapas"])
        elif p == "region": F.savez(f, **E.leer_region(L, E.CLAVE_VAL, cfgs, guardar_mapas=True))
        elif p == "w053": F.savez(f, **E.leer_w053(L, guardar_mapas=True))
        else: F.savez(f, vueltas=json.dumps(list(E.V1203_VAL)), **E.leer_1203(L.run, list(E.V1203_VAL), guardar_mapas=True))
        F.log(f"  part {p}: {time.time()-t:.0f}s")
def prob16(L, R):
    """same loop as leer(), kept as uint16 probabilities (the bench scorer works on 16 bits)"""
    m, P, S = L.m, L.P, L.S; H_, W_ = R.shape[1:]; acc = np.zeros((H_, W_), np.float32); wt = acc.copy()
    pos = [(y, x) for y in m.posiciones(H_, P, S) for x in m.posiciones(W_, P, S) if R[:, y:y+P, x:x+P].any()]
    for i in range(0, len(pos), 8):
        b = pos[i:i+8]; q = []
        for y, x in b:
            t = np.zeros((17, P, P), np.uint8); s = R[:, y:y+P, x:x+P]; t[:, :s.shape[1], :s.shape[2]] = s; q.append(m.norm_robust_u8(t))
        lo = L.run.logits(np.stack(q)[:, None].astype(np.float32)); lo = lo.reshape(len(b), -1, P, P)[:, 0]; pr = 1/(1+np.exp(-lo))
        for (y, x), z in zip(b, pr):
            h, w = min(P, H_-y), min(P, W_-x); acc[y:y+h, x:x+w] += z[:h, :w]*L.w[:h, :w]; wt[y:y+h, x:x+w] += L.w[:h, :w]
    return np.round(np.clip(np.divide(acc, wt, out=np.zeros_like(acc), where=wt > 1e-6), 0, 1)*65535).astype(np.uint16)
main()
