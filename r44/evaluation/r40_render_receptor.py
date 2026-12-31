"""r40: pila gruesa de un receptor con vc_render_tifxyz (AppImage actual: bicubico, --flip-normals), etiquetas en la
rejilla de la pila (con registro propio contra el mapa publicado de argus-v3) y paridad contra el SV publicado.

Uso: python r40_render_receptor.py <clave> <n_capas>
Salida en datos/<clave>/: pila.npy (n, h, w) uint8, valid.npy, etiquetas.npz (ink, sup, val en 0..255), meta.json.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import zarr

sys.path.insert(0, "work/r40_confirmacion/scripts")
import r40_comun as C

VC = "work/r31/tools/vc3d/squashfs-root/AppRun"
k, N = sys.argv[1], int(sys.argv[2])
D = C.R40 / "datos" / k
info = json.loads((D / "info.json").read_text())
um = info["um"]
pub = cv2.imread(str(D / "publicado" / "argus-v3.tif"), cv2.IMREAD_UNCHANGED)
Hc, Wc = pub.shape
sv = zarr.open_array(str(D / "sv.zarr" / "0"), mode="r")
n_of = sv.shape[0]
assert sv.shape[1:] == (Hc, Wc), (sv.shape, pub.shape)


def etiqueta(nombre, dy=0.0, dx=0.0):
    a = zarr.open_array(str(D / "etiquetas" / f"{nombre}.zarr" / "1"), mode="r")[:]
    um1 = float(json.loads((D / "etiquetas" / f"{nombre}.zarr" / "zarr.json").read_text())["attributes"]["ome"][
        "multiscales"][0]["datasets"][1]["coordinateTransformations"][0]["scale"][0])
    hh, ww = int(round(a.shape[0] * um1 / um)), int(round(a.shape[1] * um1 / um))
    r = cv2.resize(a, (ww, hh), interpolation=cv2.INTER_AREA)
    if dy or dx:
        r = cv2.warpAffine(r, np.float32([[1, 0, dx], [0, 1, dy]]), (ww, hh), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    o = np.zeros((Hc, Wc), np.uint8)
    h2, w2 = min(Hc, hh), min(Wc, ww)
    o[:h2, :w2] = r[:h2, :w2]
    return o, um1


sup0, um1 = etiqueta("supervision")
ys, xs = np.nonzero(sup0 > 0)
y0 = max(0, (ys.min() - 384) // 192 * 192)
x0 = max(0, (xs.min() - 384) // 192 * 192)
y1 = min(Hc // 192 * 192, -(-(ys.max() + 384) // 192) * 192)
x1 = min(Wc // 192 * 192, -(-(xs.max() + 384) // 192) * 192)
y0, y1, x0, x1 = int(y0), int(y1), int(x0), int(x1)
h, w = y1 - y0, x1 - x0
print(f"{k}: lienzo {Hc}x{Wc}, supervision y{ys.min()}-{ys.max()} x{xs.min()}-{xs.max()} -> region y{y0}-{y1} x{x0}-{x1}",
      flush=True)

# --- registro de etiquetas: corrimiento que maximiza la AUC del mapa publicado de argus-v3 en la supervision
ink0, _ = etiqueta("inklabels")
m = C.m185()
mm = (sup0 > 127) & (pub > 0)
best = None
for dy in range(-16, 17, 2):
    for dx in range(-16, 17, 2):
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        ik = cv2.warpAffine(ink0, M, (Wc, Hc), flags=cv2.INTER_NEAREST) > 127
        sp = cv2.warpAffine(sup0, M, (Wc, Hc), flags=cv2.INTER_NEAREST) > 127
        a = m.auc_u8(pub, ik, sp & (pub > 0))
        if best is None or a > best[0]:
            best = (a, dy, dx)
a0 = m.auc_u8(pub, ink0 > 127, mm)
dy, dx = best[1], best[2]
for ddy in (-1, 0, 1):
    for ddx in (-1, 0, 1):
        M = np.float32([[1, 0, best[2] + ddx], [0, 1, best[1] + ddy]])
        ik = cv2.warpAffine(ink0, M, (Wc, Hc), flags=cv2.INTER_NEAREST) > 127
        sp = cv2.warpAffine(sup0, M, (Wc, Hc), flags=cv2.INTER_NEAREST) > 127
        a = m.auc_u8(pub, ik, sp & (pub > 0))
        if a > best[0]:
            best = (a, best[1] + ddy, best[2] + ddx)
dy, dx = best[1], best[2]
print(f"registro: AUC sin corrimiento {a0:.4f}, con (dy,dx)=({dy},{dx}) {best[0]:.4f}", flush=True)
lab = {n: etiqueta(n, dy, dx)[0][y0:y1, x0:x1] for n in ("inklabels", "supervision", "validation")}

# --- render
T = C.R40 / "tmp" / f"render_{k}"
shutil.rmtree(T, ignore_errors=True)
t0 = time.time()
cmd = [VC, "vc_render_tifxyz", "-v", str(D / "ct.zarr"), "-g", "0", "--scale", "1", "-s", str(D / "malla"), "-n", str(N),
       "--slice-step", "1", "--flip-normals", "--cache-gb", "8", "--crop-x", str(x0), "--crop-y", str(y0),
       "--crop-width", str(w), "--crop-height", str(h), "--tif-output", str(T)]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-400:], r.stderr[-400:], flush=True)
fs = sorted(glob.glob(str(T / "*.tif")), key=lambda p: int(os.path.basename(p).split(".")[0]))
assert len(fs) == N, len(fs)
S = np.lib.format.open_memmap(str(D / "pila.npy"), mode="w+", dtype=np.uint8, shape=(N, h, w))
for i, f in enumerate(fs):
    a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    S[i] = a if a.dtype == np.uint8 else np.clip(a, 0, 255).astype(np.uint8)
S.flush()
shutil.rmtree(T)
t_render = time.time() - t0
valid = np.asarray(S).max(0) > 0
np.save(D / "valid.npy", valid)
np.savez_compressed(D / "etiquetas.npz", ink=lab["inklabels"], sup=lab["supervision"], val=lab["validation"])
offs = np.arange(N) - (N - 1) / 2.0
des = (N - n_of) // 2

# --- paridad contra el SV publicado (capa oficial i = capa i + des)
P = np.asarray(sv[:, y0:y1, x0:x1])
par = []
for i in range(n_of):
    a, p = S[i + des], P[i]
    mk = (a > 0) & (p > 0)
    par.append(dict(capa_oficial=i, ident=float((a[mk] == p[mk]).mean()), dif_media=float(np.abs(a[mk].astype(int) - p[mk]).mean()),
                    pearson=float(np.corrcoef(a[mk].astype(np.float32)[::7], p[mk].astype(np.float32)[::7])[0, 1])))
meta = dict(clave=k, um=um, n=N, offsets=offs.tolist(), n_oficial=n_of, desfase_oficial=des, region=[y0, y1, x0, x1],
            lienzo=[Hc, Wc], registro_etiquetas=dict(dy=dy, dx=dx, auc=best[0], auc_sin=a0), seg_render=round(t_render, 1),
            render=" ".join(cmd[1:]), frac_valid=float(valid.mean()),
            paridad_sv=dict(pearson_mediana=float(np.median([q["pearson"] for q in par])),
                            ident_mediana=float(np.median([q["ident"] for q in par])), por_capa=par))
(D / "meta.json").write_text(json.dumps(meta, indent=1, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
print(json.dumps({q: meta[q] for q in ("region", "registro_etiquetas", "seg_render", "frac_valid")}),
      json.dumps({q: v for q, v in meta["paridad_sv"].items() if q != "por_capa"}), flush=True)
