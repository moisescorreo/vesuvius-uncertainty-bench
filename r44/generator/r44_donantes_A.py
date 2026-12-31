"""r44: banco ampliado de plantillas de hueco de PHerc1203 BANDA A (particion r42: A = entrenamiento).

Copia adaptada de r40_donantes_1203.py (mismo render vc_render_tifxyz, mismos ajustes: bicubico, --flip-normals,
41 capas, + = hacia afuera; mismas caras r40_comun.caras y umbrales r40_comun.picos; mismo criterio de cuadro de
96 px: aire en las 3 capas delante de la cara externa 0.15-0.6 = hueco, <= 0.05 = contacto/placebo). Cambios:
  * solo banda A (A_cw_30000), todas las vueltas w015..w060 con >= 1.5 Mpx validos;
  * hasta 24 cuadros por tipo y vuelta (r40: 12), semilla propia (crc32 r44_<vuelta>);
  * temporales y salida en work/r44_train (no toca r40).
Uso: python r44_donantes_A.py <indice_proceso> <n_procesos>
Salida: work/r44_train/donantes_A/A_cw_30000_<w>.npz (M, V, pos, Mc, Vc, posc, q, grupo) + resumen_<i>.json
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, "work/r40_confirmacion/scripts")
import r40_comun as C  # noqa: E402  (solo lectura: picos, caras, cuantiles)

VC = "work/r31/tools/vc3d/squashfs-root/AppRun"
VOL = "work/r31/datos/PHerc1203/ct.zarr"
RUNS = "work/r31/runs"
R44 = Path("work/r44_train")
O = R44 / "donantes_A"
TMP = R44 / "tmp"
O.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)
N, K, Q, NMAX = 41, 8, 96, 24
RUN = "A_cw_30000"
ip, np_ = int(sys.argv[1]), int(sys.argv[2])
WS = [f"w{i:03d}" for i in range(15, 61) if Path(f"{RUNS}/{RUN}/meshes/fitted/w{i:03d}").exists()]
WS = WS[ip::np_]


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def render(w):
    T = TMP / f"d1203_{RUN}_{w}"
    shutil.rmtree(T, ignore_errors=True)
    cmd = [VC, "vc_render_tifxyz", "-v", VOL, "-g", "0", "--scale", "1", "-s", f"{RUNS}/{RUN}/meshes/fitted/{w}", "-n",
           str(N), "--slice-step", "1", "--flip-normals", "--cache-gb", "3", "--tif-output", str(T)]
    subprocess.run(cmd, capture_output=True, text=True)
    fs = sorted(glob.glob(str(T / "*.tif")), key=lambda p: int(os.path.basename(p).split(".")[0]))
    if len(fs) != N:
        shutil.rmtree(T, ignore_errors=True)
        return None
    S = np.stack([cv2.imread(f, cv2.IMREAD_UNCHANGED) for f in fs]).astype(np.uint8)
    shutil.rmtree(T)
    return S


resumen = {}
for w in WS:
    if (O / f"{RUN}_{w}.npz").exists():
        continue
    t0 = time.time()
    S = render(w)
    if S is None:
        log(f"{w}: render fallo")
        continue
    valid = S.max(0) > 0
    if valid.sum() < 1.5e6:
        log(f"{w}: {valid.sum() / 1e6:.2f} Mpx validos, se omite")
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
    uf = lambda x, n: ndi.uniform_filter(x.astype(np.float32), n, mode="constant")  # noqa: E731
    fa = uf(aire, Q)
    vv = uf(valid, Q)
    okb = np.isfinite(ci["fR"]).astype(np.float32)
    okp = np.zeros((H, Wd), np.float32)
    up = cv2.resize(okb, (okb.shape[1] * 16, okb.shape[0] * 16), interpolation=cv2.INTER_NEAREST)
    okp[:up.shape[0], :up.shape[1]] = up[:H, :Wd]
    fo = uf(okp, Q)
    g = np.zeros((H, Wd), bool)
    g[48:H - 48:48, 48:Wd - 48:48] = True
    base = g & (vv >= 0.99) & (fo >= 0.6)
    r2 = np.random.default_rng(zlib.crc32(f"r44_{RUN}_{w}".encode()))
    out = {}
    for nom, ok in (("hueco", base & (fa >= 0.15) & (fa <= 0.6)), ("contacto", base & (fa <= 0.05))):
        ys, xs = np.nonzero(ok)
        sel = []
        for i in r2.permutation(len(ys)):
            if all(max(abs(ys[i] - a), abs(xs[i] - b)) >= Q for a, b in sel):
                sel.append((int(ys[i]), int(xs[i])))
            if len(sel) >= NMAX:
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
    np.savez_compressed(O / f"{RUN}_{w}.npz", M=out["hueco"][0], V=out["hueco"][1], pos=out["hueco"][2],
                        Mc=out["contacto"][0], Vc=out["contacto"][1], posc=out["contacto"][2],
                        q=C.cuantiles(S, valid), grupo="r44")
    resumen[w] = dict(mpx=round(float(valid.sum() / 1e6), 2), umbrales=U, frac_bloques=ci["frac_R"],
                      aire_delante_medio=float(aire[valid].mean()), n_hueco=len(out["hueco"][2]),
                      n_contacto=len(out["contacto"][2]), s=round(time.time() - t0, 1))
    log(f"{w}: {resumen[w]}")
    (O / f"resumen_{ip}.json").write_text(json.dumps(resumen, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
log("FIN")
