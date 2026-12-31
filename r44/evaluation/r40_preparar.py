"""r40: preparacion de un receptor (pila gruesa ya renderizada).

1) umbrales de aire/papiro, caras recto y verso (implementacion propia), fraccion de aire delante de cada cara;
2) lecturas completas de la region con argus-v3 y reader-v3 en las 4 configuraciones cara x direccion
   (a) recto, orden del atlas; (b) recto invertida; (c) verso hacia afuera; (d) verso hacia el eje) -> AUC vs etiquetas;
3) sitios elegibles (celdas de 192 px alineadas a la rejilla del atlas) sin tinta segun etiquetas Y segun los lectores
   en la configuracion validada (a), y seleccion aleatoria con semilla fija y separacion >= 2 celdas;
4) plantillas de huecos del PROPIO rollo (lado libre de cualquiera de las dos caras) y celdas de contacto (placebo).
Uso: python r40_preparar.py <clave> [--max-sitios 120]
"""
import json
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, "work/r40_confirmacion/scripts")
import r40_comun as C

SEMILLA = 40
K = 8                     # capas de plantilla delante de la cara
CELDA = 192
k = sys.argv[1]
MAXS = int(sys.argv[sys.argv.index("--max-sitios") + 1]) if "--max-sitios" in sys.argv else 120
D = C.R40 / "datos" / k
O = C.R40 / "res" / k
O.mkdir(parents=True, exist_ok=True)
LOG = O / "preparar.log"
meta = json.loads((D / "meta.json").read_text())
S = np.load(D / "pila.npy")
valid = np.load(D / "valid.npy")
E = np.load(D / "etiquetas.npz")
ink, sup = E["ink"] > 127, E["sup"] > 127
L, H, W = S.shape
offs = np.asarray(meta["offsets"])
C.log(f"{k}: pila {S.shape}, valid {valid.mean():.3f}, tinta {ink.mean():.4f}, supervision {sup.mean():.3f}", LOG)

U = C.picos(S, valid)
q = C.cuantiles(S, valid)
fR, fV, cinfo = C.caras(S, offs, valid)
C.log(f"umbrales {U}; caras: recto med {cinfo['med_R']:.2f} ({cinfo['frac_R']:.2f} bloques), verso med "
      f"{cinfo['med_V']:.2f} ({cinfo['frac_V']:.2f})", LOG)


def capa_de_offset(o):
    return np.clip(np.rint(o + (L - 1) / 2.0), 0, L - 1).astype(np.int64)


jR, jV = capa_de_offset(fR), capa_de_offset(fV)


def frac_aire(jf, s, ks=(1, 2, 3), thr=U["T40"]):
    acc = np.zeros((H, W), np.float32)
    for kk in ks:
        idx = np.clip(jf + s * kk, 0, L - 1)
        v = np.take_along_axis(S, idx[None], 0)[0]
        acc += (v < thr) & (v > 0)
    return acc / len(ks)


aR, aV = frac_aire(jR, +1), frac_aire(jV, -1)
aR_in, aV_in = frac_aire(jR, -1), frac_aire(jV, +1)          # detras de la cara (dentro de la hoja)
C.log(f"aire delante: recto {aR[valid].mean():.3f}, verso {aV[valid].mean():.3f}; detras: recto {aR_in[valid].mean():.3f},"
      f" verso {aV_in[valid].mean():.3f}", LOG)

# ventanas de lectura (indices de la pila): atlas = 17 centrales del SV oficial
A0 = meta["desfase_oficial"] + meta["n_oficial"] // 2 - 8
cA = A0 + 8
cV = cA + int(round(cinfo["med_V"] - offs[cA]))
VENT = {"a": (cA, +1), "b": (cA, -1), "c": (cV, -1), "d": (cV, +1)}
C.log(f"ventanas: atlas A0={A0} (offset centro {offs[cA]}), verso centro {cV} (offset {offs[cV]})", LOG)


def ventana(R, cfg):
    c, s = VENT[cfg]
    idx = np.arange(c - 8, c + 9)
    return R[idx[::s]] if s > 0 else R[idx[::-1]]


# lecturas completas con argus y reader (rejilla con origen en la region = multiplo de 192 del lienzo)
m = C.m185()
mapas = {}
met = {}
for nom in ("argus-v3", "reader-v3"):
    Lr = C.LectorInk9(nom, "cuda", batch=12)
    for cfg in "abcd":
        t0 = time.time()
        mp = Lr.leer([np.ascontiguousarray(ventana(S, cfg))])[0]
        mapas[f"{nom}_{cfg}"] = mp
        zona = valid & sup
        a = m.auc_u8(mp, ink, zona)
        met[f"{nom}_{cfg}"] = dict(auc=a, f128_tinta=float((mp[zona & ink] >= 128).mean()),
                                   f128_sintinta=float((mp[zona & ~ink] >= 128).mean()), f128=float((mp[valid] >= 128).mean()),
                                   seg=round(time.time() - t0, 1))
        C.log(f"  {nom} ({cfg}): {met[f'{nom}_{cfg}']}", LOG)
    del Lr
    import torch
    torch.cuda.empty_cache()
# paridad con el mapa publicado (config a)
import cv2
y0, y1, x0, x1 = meta["region"]
for nom in ("argus-v3", "reader-v3"):
    P_ = cv2.imread(str(D / "publicado" / f"{nom}.tif"), cv2.IMREAD_UNCHANGED)[y0:y1, x0:x1]
    mp = mapas[f"{nom}_a"]
    mk = valid & (P_ > 0)
    met[f"{nom}_a"].update(pearson_vs_publicado=float(np.corrcoef(mp[mk][::5].astype(float), P_[mk][::5].astype(float))[0, 1]),
                           auc_publicado=m.auc_u8(P_, ink, valid & sup & (P_ > 0)))
np.savez_compressed(O / "mapas_base.npz", **mapas, valid=valid, ink=ink, sup=sup, aR=(aR * 255).astype(np.uint8),
                    aV=(aV * 255).astype(np.uint8), fR=fR, fV=fV)

# sitios: cuadros de Q px en rejilla de 48 px, recorte de 576 centrado; clases S (supervisada) y U (no supervisada)
Q, MARG, ESP = 96, 40, 192
dil40 = ndi.binary_dilation(ink, iterations=MARG)
dil80 = ndi.binary_dilation(ink, iterations=80)
fA = (mapas["argus-v3_a"] >= 128).astype(np.float32)
fRr = (mapas["reader-v3_a"] >= 128).astype(np.float32)
uf = lambda x, n: ndi.uniform_filter(x.astype(np.float32), n, mode="constant")
ii40, ii80, ss = uf(dil40, Q), uf(dil80, Q), uf(sup, Q)
ss80 = uf(sup, Q + 160)
aa, rr = uf(fA, Q + 32), uf(fRr, Q + 32)
vv = uf(valid, 576)
import cv2 as _cv
okR = _cv.resize(np.isfinite(cinfo["fR"]).astype(np.float32), (cinfo["fR"].shape[1] * 16, cinfo["fR"].shape[0] * 16),
                 interpolation=_cv.INTER_NEAREST)
okV = _cv.resize(np.isfinite(cinfo["fV"]).astype(np.float32), (cinfo["fV"].shape[1] * 16, cinfo["fV"].shape[0] * 16),
                 interpolation=_cv.INTER_NEAREST)
cara_ok = np.zeros((H, W), np.float32)
hh, ww = okR.shape
cara_ok[:hh, :ww] = np.minimum(uf(okR, Q), uf(okV, Q))
g = np.zeros((H, W), bool)
g[288:H - 288 + 1:48, 288:W - 288 + 1:48] = True
base_ok = g & (vv >= 0.98) & (cara_ok >= 0.6)
okS = base_ok & (ii40 == 0) & (ss >= 0.95) & (aa <= 0.05) & (rr <= 0.05)
okU = base_ok & (ss80 == 0) & (ii80 == 0) & (aa <= 0.02) & (rr <= 0.02)
rng = np.random.default_rng(SEMILLA)
sitios = []
for clase, ok in (("S", okS), ("U", okU)):
    ys, xs = np.nonzero(ok)
    n0 = len(sitios)
    for i in rng.permutation(len(ys)):
        if all(max(abs(ys[i] - a), abs(xs[i] - b)) >= ESP for a, b, _ in sitios):
            sitios.append((int(ys[i]), int(xs[i]), clase))
        if len(sitios) - n0 >= MAXS:
            break
nS = sum(1 for x in sitios if x[2] == "S")
C.log(f"sitios: candidatos S {int(okS.sum())}, U {int(okU.sum())}; elegidos S {nS}, U {len(sitios) - nS}", LOG)

# plantillas del propio rollo: cuadros Q (lejos de los sitios) con aire delante de alguna cara en [0.15, 0.6];
# placebo propio = papiro del cuerpo de la hoja (2..9 capas detras de la cara) del mismo cuadro
fa = {"R": uf(aR, Q), "V": uf(aV, Q)}
lejos = np.ones((H, W), bool)
for cy, cx, _ in sitios:
    lejos[max(0, cy - 192):cy + 192, max(0, cx - 192):cx + 192] = False
cands = []
for cara in ("R", "V"):
    ys, xs = np.nonzero(g & lejos & (vv >= 0.9) & (fa[cara] >= 0.15) & (fa[cara] <= 0.6))
    cands += [(int(y), int(x), cara) for y, x in zip(ys, xs)]
rng2 = np.random.default_rng(SEMILLA + 1)
sel_p = [cands[i] for i in rng2.permutation(len(cands))[:80]]
Mt, Vt, Vb = [], [], []
h2 = Q // 2
for cy, cx, cara in sel_p:
    ys, xs = slice(cy - h2, cy + h2), slice(cx - h2, cx + h2)
    jf, s_ = (jR, +1) if cara == "R" else (jV, -1)
    mk = np.zeros((K, Q, Q), bool)
    vv_ = np.zeros((K, Q, Q), np.uint8)
    vb_ = np.zeros((K, Q, Q), np.uint8)
    for kk in range(1, K + 1):
        idx = np.clip(jf[ys, xs] + s_ * kk, 0, L - 1)
        v = np.take_along_axis(S[:, ys, xs], idx[None], 0)[0]
        mk[kk - 1] = (v < U["T40"]) & (v > 0)
        vv_[kk - 1] = v
        idx = np.clip(jf[ys, xs] - s_ * (1 + kk), 0, L - 1)
        vb_[kk - 1] = np.take_along_axis(S[:, ys, xs], idx[None], 0)[0]
    Mt.append(mk)
    Vt.append(vv_)
    Vb.append(vb_)
np.savez_compressed(O / "plantillas_propias.npz", M=np.array(Mt), V=np.array(Vt), Vcuerpo=np.array(Vb),
                    info=np.array([(a, b, 0 if c == "R" else 1) for a, b, c in sel_p], np.int32), q=q)
C.log(f"plantillas propias: {len(Mt)} (de {len(cands)} cuadros con aire 0.15-0.6); aire k=1..3 medio "
      f"{np.mean([m_[:3].mean() for m_ in Mt]) if Mt else float('nan'):.3f}", LOG)
# celdas con tinta etiquetada (control positivo): cuadros Q con >= 20 % de tinta, lejos de los sitios
ys, xs = np.nonzero(g & lejos & (uf(ink, Q) >= 0.2) & (vv >= 0.95))
sel_t = [(int(ys[i]), int(xs[i])) for i in np.random.default_rng(SEMILLA + 2).permutation(len(ys))[:40]]
np.save(O / "celdas_tinta.npy", np.array(sel_t, np.int32).reshape(-1, 2))
C.log(f"celdas de tinta para el control positivo: {len(sel_t)} (de {len(ys)})", LOG)
np.savez_compressed(O / "campos.npz", fR=fR, fV=fV, aR=aR, aV=aV)

# perfil medio de CT (para la figura de geometria) en celdas de sitio
prof = np.array([S[:, cy - 48:cy + 48, cx - 48:cx + 48].reshape(L, -1).mean(1) for cy, cx, _ in sitios])
out = dict(clave=k, umbrales=U, caras={q_: v for q_, v in cinfo.items() if not isinstance(v, np.ndarray)},
           ventanas={c: [int(v[0]), int(v[1])] for c, v in VENT.items()}, offsets_centro=dict(a=float(offs[cA]), c=float(offs[cV])),
           lecturas_completas=met, candidatos=dict(S=int(okS.sum()), U=int(okU.sum())), sitios=[[a, b, c] for a, b, c in sitios],
           plantillas_propias=len(Mt), celdas_tinta=len(sel_t), perfil_medio_sitios=prof.mean(0).tolist(),
           aire_delante=dict(R=float(aR[valid].mean()), V=float(aV[valid].mean()), R_detras=float(aR_in[valid].mean()),
                             V_detras=float(aV_in[valid].mean())))
(O / "preparar.json").write_text(json.dumps(out, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
C.log("FIN preparar", LOG)
