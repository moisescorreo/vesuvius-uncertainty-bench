"""r40: plantillas de huecos de PHerc1203 (cara externa, lado libre hacia afuera) para inyectar en los receptores.

Render propio de cada vuelta con vc_render_tifxyz (mismo AppImage y ajustes: bicubico, --flip-normals, 41 capas;
+ = hacia afuera en estas mallas del spiral fit, r34/r38) sobre el CT local de 1203 en vast.
Vueltas: las fuertes de r38 (A w031 w032 w038, B w032 w033, C w026 w031) + 3 al azar por banda (semilla 40) entre
w015..w060 con >= 1.5 Mpx validos.
Por vuelta: umbrales, caras (r40_comun.caras), aire en las 3 capas delante de la cara externa; cuadros de 96 px con
aire 0.15-0.6 (plantillas de hueco) y <= 0.05 (contacto = placebo con papiro real de 1203).
Salida: res/donantes_1203/<run>_<w>.npz (M, V, Vc, cuantiles, info) y resumen.json.
"""
import glob
import json
import os
import shutil
import subprocess
import zlib
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, "work/r40_confirmacion/scripts")
import r40_comun as C

VC = "work/r31/tools/vc3d/squashfs-root/AppRun"
VOL = "work/r31/datos/PHerc1203/ct.zarr"
RUNS = "work/r31/runs"
O = C.R40 / "res" / "donantes_1203"
O.mkdir(parents=True, exist_ok=True)
N, K, Q = 41, 8, 96
FUERTES = [("A_cw_30000", "w031"), ("A_cw_30000", "w032"), ("A_cw_30000", "w038"), ("B_cw_30000", "w032"),
           ("B_cw_30000", "w033"), ("C_cw_30000", "w026"), ("C_cw_30000", "w031")]
rng = np.random.default_rng(40)
AZAR = []
for r in ("A_cw_30000", "B_cw_30000", "C_cw_30000"):
    ws = [f"w{i:03d}" for i in range(15, 61) if (r, f"w{i:03d}") not in FUERTES]
    AZAR += [(r, w) for w in rng.permutation(ws)[:6]]
resumen = {}


def render(run, w):
    T = C.R40 / "tmp" / f"d1203_{run}_{w}"
    shutil.rmtree(T, ignore_errors=True)
    cmd = [VC, "vc_render_tifxyz", "-v", VOL, "-g", "0", "--scale", "1", "-s", f"{RUNS}/{run}/meshes/fitted/{w}", "-n",
           str(N), "--slice-step", "1", "--flip-normals", "--cache-gb", "4", "--tif-output", str(T)]
    subprocess.run(cmd, capture_output=True, text=True)
    fs = sorted(glob.glob(str(T / "*.tif")), key=lambda p: int(os.path.basename(p).split(".")[0]))
    if len(fs) != N:
        return None
    S = np.stack([cv2.imread(f, cv2.IMREAD_UNCHANGED) for f in fs]).astype(np.uint8)
    shutil.rmtree(T)
    return S


n_azar_ok = {"A": 0, "B": 0, "C": 0}
for grupo, lista in (("fuerte", FUERTES), ("azar", AZAR)):
    for run, w in lista:
        if grupo == "azar" and n_azar_ok[run[0]] >= 3:
            continue
        S = render(run, w)
        if S is None:
            C.log(f"{run} {w}: render fallo")
            continue
        valid = S.max(0) > 0
        if valid.sum() < 1.5e6:
            C.log(f"{run} {w}: {valid.sum() / 1e6:.2f} Mpx validos, se omite")
            continue
        L, H, Wd = S.shape
        offs = np.arange(N) - (N - 1) / 2.0
        U = C.picos(S, valid)
        fR, fV, ci = C.caras(S, offs, valid)
        jR = np.clip(np.rint(fR + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
        aire = np.zeros((H, Wd), np.float32)
        for kk in (1, 2, 3):
            v = np.take_along_axis(S, np.clip(jR + kk, 0, L - 1)[None], 0)[0]
            aire += (v < U["T40"]) & (v > 0)
        aire /= 3
        uf = lambda x, n: ndi.uniform_filter(x.astype(np.float32), n, mode="constant")
        fa = uf(aire, Q)
        vv = uf(valid, Q)
        okb = np.isfinite(ci["fR"]).astype(np.float32)
        okp = np.zeros((H, Wd), np.float32)
        up = cv2.resize(okb, (okb.shape[1] * 16, okb.shape[0] * 16), interpolation=cv2.INTER_NEAREST)
        okp[:up.shape[0], :up.shape[1]] = up
        fo = uf(okp, Q)
        g = np.zeros((H, Wd), bool)
        g[48:H - 48:48, 48:Wd - 48:48] = True
        base = g & (vv >= 0.99) & (fo >= 0.6)
        r2 = np.random.default_rng(zlib.crc32(f"{run}_{w}".encode()))
        out = {}
        for nom, ok, nmax in (("hueco", base & (fa >= 0.15) & (fa <= 0.6), 12), ("contacto", base & (fa <= 0.05), 12)):
            ys, xs = np.nonzero(ok)
            sel = []
            for i in r2.permutation(len(ys)):
                if all(max(abs(ys[i] - a), abs(xs[i] - b)) >= Q for a, b in sel):
                    sel.append((int(ys[i]), int(xs[i])))
                if len(sel) >= nmax:
                    break
            Ms, Vs = [], []
            for cy, cx in sel:
                ys_, xs_ = slice(cy - 48, cy + 48), slice(cx - 48, cx + 48)
                mk = np.zeros((K, Q, Q), bool)
                vl = np.zeros((K, Q, Q), np.uint8)
                for kk in range(1, K + 1):
                    v = np.take_along_axis(S[:, ys_, xs_], np.clip(jR[ys_, xs_] + kk, 0, L - 1)[None], 0)[0]
                    mk[kk - 1] = (v < U["T40"]) & (v > 0)
                    vl[kk - 1] = v
                Ms.append(mk)
                Vs.append(vl)
            out[nom] = (np.array(Ms).reshape(-1, K, Q, Q), np.array(Vs).reshape(-1, K, Q, Q), np.array(sel).reshape(-1, 2))
        np.savez_compressed(O / f"{run}_{w}.npz", M=out["hueco"][0], V=out["hueco"][1], pos=out["hueco"][2],
                            Mc=out["contacto"][0], Vc=out["contacto"][1], posc=out["contacto"][2],
                            q=C.cuantiles(S, valid), grupo=grupo)
        resumen[f"{run}_{w}"] = dict(grupo=grupo, mpx=round(float(valid.sum() / 1e6), 2), umbrales=U,
                                     cara_ext_med=ci["med_R"], cara_int_med=ci["med_V"], frac_bloques=ci["frac_R"],
                                     aire_delante_medio=float(aire[valid].mean()), n_hueco=len(out["hueco"][2]),
                                     n_contacto=len(out["contacto"][2]),
                                     aire_k1_3_plantillas=float(out["hueco"][0][:, :3].mean()) if len(out["hueco"][2]) else None)
        if grupo == "azar":
            n_azar_ok[run[0]] += 1
        C.log(f"{run} {w} ({grupo}): {resumen[f'{run}_{w}']}")
(O / "resumen.json").write_text(json.dumps(resumen, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
C.log("FIN donantes")
