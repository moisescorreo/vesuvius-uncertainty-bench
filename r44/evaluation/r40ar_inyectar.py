"""r40: experimento de inyeccion por sitio (implementacion independiente de r38; ver PLAN.md).

Uso: python r40_inyectar.py <clave> --lectores argus-v3,reader-v3,... [--fuente pila|sv] [--sitios i0:i1]
           [--sin-sinteticos] [--solo-nucleo] [--max-sitios N] [--tag nombre]
Por sitio (cuadro Q = 96 px, recorte 576 centrado) y cara (R: recto, lado libre +; V: verso, lado libre -):
  base | hF/pF (hueco 1203 de vuelta fuerte / placebo papiro 1203) | hZ/pZ (vuelta al azar) | plisa (placebo r38)
  | hown/pown (hueco propio / papiro del cuerpo de la hoja) | hT2/pT2 (banda completa) | sinteticos | tinta/ptinta (R)
Lecturas: R -> (a) atlas y (b) invertida; V -> (c) hacia afuera y (d) hacia el eje; + congelada y permutada para hF.
Salida: res/<clave>/iny_<tag>.npz (registros con histograma de 64 niveles por region) y mapas de ejemplo.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, "work/r40_studio/scripts")
import r40_comun as C
from lector_ar import LectorAr

ap = argparse.ArgumentParser()
ap.add_argument("clave")
ap.add_argument("--lectores", default="argus-v3,reader-v3")
ap.add_argument("--fuente", default="pila")
ap.add_argument("--sitios", default=None)
ap.add_argument("--sin-sinteticos", action="store_true")
ap.add_argument("--solo-nucleo", action="store_true", help="Hecate/v8-in: base, hF, pF, hZ, pZ, hown, pown en a y c")
ap.add_argument("--max-sitios", type=int, default=None)
ap.add_argument("--tag", default=None)
ap.add_argument("--ejemplos", type=int, default=4)
A = ap.parse_args()
k = A.clave
TAG = A.tag or f"{A.fuente}_{A.lectores.replace(',', '+')}"
D = C.R40 / "datos" / k
O = C.R40 / "res" / k
LOG = O / f"iny_{TAG}.log"
prep = json.loads((O / "preparar.json").read_text())
meta = json.loads((D / "meta.json").read_text())
um = meta["um"]
K, Q, CR = 8, 96, 576
h2 = Q // 2
SQ = slice(CR // 2 - h2, CR // 2 + h2)          # 240:336

# ------------------------------------------------------------------ pila (render propio o SV publicado)
if A.fuente == "pila":
    S = np.load(D / "pila.npy", mmap_mode="r")
    L = S.shape[0]
    offs = np.asarray(meta["offsets"])
    ven = {c: tuple(v) for c, v in prep["ventanas"].items()}
    camp = np.load(O / "campos.npz")
    fR, fV = camp["fR"], camp["fV"]
    U = prep["umbrales"]
else:
    import zarr
    y0r, y1r, x0r, x1r = meta["region"]
    sv = zarr.open_array(str(D / "sv.zarr" / "0"), mode="r")
    S = np.asarray(sv[:, y0r:y1r, x0r:x1r])
    L = S.shape[0]
    offs = np.arange(L) - (L - 1) / 2.0
    valid_sv = S.max(0) > 0
    U = C.picos(S, valid_sv)
    fR, fV, ci = C.caras(S, offs, valid_sv)
    cA = L // 2 - 8 + 8
    cV = cA + int(round(ci["med_V"] - offs[cA]))
    ven = {"a": (cA, 1), "b": (cA, -1), "c": (cV, -1), "d": (cV, 1)}
    C.log(f"SV publicado: {S.shape}, caras R {ci['med_R']:.2f} V {ci['med_V']:.2f}, ventanas {ven}", LOG)
H, W = S.shape[1:]
qR = C.cuantiles(np.asarray(S[:, ::4, ::4]), np.asarray(S[:, ::4, ::4]).max(0) > 0, paso=1)
Ssub = np.asarray(S[:, ::6, ::6])
vsub = Ssub[Ssub > 0]
q_aire = np.percentile(vsub[vsub < U["T25"]], np.linspace(0, 100, 201))
q_pap = np.percentile(vsub[vsub > U["T55"]], np.linspace(0, 100, 201))
del Ssub, vsub
CFG_CARA = {"R": ("a", "b"), "V": ("c", "d")}
SENT = {"R": +1, "V": -1}

# ------------------------------------------------------------------ plantillas
don = sorted((C.R40 / "res" / "donantes_1203").glob("*_w*.npz"))
TF, TZ = [], []
for f in don:
    z = np.load(f)
    if len(z["M"]) == 0 or len(z["Mc"]) == 0:
        continue
    item = (f.stem, z["M"], z["V"], z["Vc"], z["q"])
    (TF if str(z["grupo"]) == "fuerte" else TZ).append(item)
assert TF and TZ, (len(TF), len(TZ))
own = np.load(O / "plantillas_propias.npz")
celdas_tinta = np.load(O / "celdas_tinta.npy")
E = np.load(D / "etiquetas.npz")
ink_full = E["ink"] > 127
perm17 = C.m185().perm_fija(17)
sitios = prep["sitios"] if A.fuente == "pila" else prep["sitios"]
if A.sitios:
    i0, i1 = map(int, A.sitios.split(":"))
    sitios = sitios[i0:i1]
if A.max_sitios:
    sitios = sitios[:A.max_sitios]
C.log(f"{k} fuente {A.fuente}: {len(sitios)} sitios, lectores {A.lectores}, plantillas 1203 fuertes "
      f"{sum(len(t[1]) for t in TF)} ({len(TF)} vueltas), azar {sum(len(t[1]) for t in TZ)} ({len(TZ)} vueltas), "
      f"propias {len(own['M'])}", LOG)


def mapear(v, qs, qd):
    return np.interp(v.astype(np.float32), qs, qd).astype(np.float32)


def campo_ruido(rng, shape, sigma=0.8):
    g = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)
    g /= max(g.std(), 1e-6)
    from scipy.special import ndtr
    return ndtr(g)


def aplicar(Cr, jF, s, M, V, kks, sigma=1.0):
    """Cr: (L, CR, CR) float32 (se modifica). jF: (CR, CR) capa de la cara. M, V: (n, Q, Q) mascara y valores,
    colocados en las capas jF + s*kk (kk de kks) del cuadro central, con borde suave SOLO en el plano."""
    P = 4
    for i, kk in enumerate(kks):
        m = M[i]
        if not m.any():
            continue
        mp = np.zeros((Q + 2 * P, Q + 2 * P), np.float32)
        mp[P:-P, P:-P] = m
        vp = np.zeros_like(mp)
        vp[P:-P, P:-P] = np.where(m, V[i], 0)
        a = np.maximum(ndi.gaussian_filter(mp, sigma), mp)
        num = ndi.gaussian_filter(vp, sigma)
        den = ndi.gaussian_filter(mp, sigma)
        vb = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0)
        vb[mp > 0] = vp[mp > 0]
        ys = slice(SQ.start - P, SQ.stop + P)
        jj = np.clip(jF[ys, ys] + s * kk, 0, L - 1)
        sub = Cr[:, ys, ys]
        cur = np.take_along_axis(sub, jj[None], 0)[0]
        new = (1 - a) * cur + a * vb
        np.put_along_axis(sub, jj[None], new[None], 0)


def a_u8(Cr):
    return np.clip(np.rint(Cr), 0, 255).astype(np.uint8)


def ventana(St, cfg, ctx=0):
    c, s = ven[cfg]
    idx = np.arange(c - 8 - ctx, c + 9 + ctx)
    idx = np.clip(idx, 0, L - 1)
    return np.ascontiguousarray(St[idx] if s > 0 else St[idx[::-1]])


def disco(E_):
    yy, xx = np.mgrid[:Q, :Q] - (Q - 1) / 2.0
    return (yy ** 2 + xx ** 2) <= (E_ / 2.0) ** 2 if E_ < Q else np.ones((Q, Q), bool)


def sintetico(base_g, h, d, c, ell, E_, lado, rng_v):
    g = ndi.gaussian_filter(base_g, ell)
    reg = disco(E_)
    if c >= 1.0:
        m2 = reg
    else:
        thr = np.quantile(g[reg], 1 - c)
        m2 = (g >= thr) & reg
    kks = list(range(d, d + h)) if lado == "delante" else [-x for x in range(d, d + h)]
    M = np.repeat(m2[None], h, 0)
    V = np.stack([np.interp(campo_ruido(rng_v, (Q, Q)) * 100, np.linspace(0, 100, 201), q_aire) for _ in range(h)])
    return M, V.astype(np.float32), kks


REF = dict(h=3, d=1, c=0.5, ell=6, E=96, lado="delante")
SINT = [("s_ref", REF)]
for h_ in (1, 2, 5, 8):
    SINT.append((f"s_h{h_}", dict(REF, h=h_)))
for d_ in (2, 3, 5, 8):
    SINT.append((f"s_d{d_}", dict(REF, d=d_)))
for c_ in (0.1, 0.2, 0.35, 0.6, 0.9):
    SINT.append((f"s_c{c_}", dict(REF, c=c_)))
for l_ in (2, 4, 8, 16):
    SINT.append((f"s_l{l_}", dict(REF, ell=l_)))
for e_ in (16, 32, 64, 96):
    SINT.append((f"s_E{e_}", dict(REF, c=1.0, E=e_)))
SINT.append(("s_detras", dict(REF, lado="detras")))

# ------------------------------------------------------------------ lectores
LECT = {}
for nom in A.lectores.split(","):
    if nom == "hecate":
        LECT[nom] = C.LectorHecate("cuda", batch=24)
    elif nom == "v8in":
        LECT[nom] = C.LectorV8in("cuda", batch=8)
    else:
        LECT[nom] = LectorAr(nom)
LENTOS = {"hecate", "v8in"}
V5C = {'base', 'hF', 'pF', 'hown', 'pown', 'tinta', 'ptinta'}
NUCLEO = {"base", "hF", "pF", "hZ", "pZ", "hown", "pown"}

REG = dict(sitio=[], cara=[], cfg=[], lector=[], cond=[], region=[], hist=[])
cond_ids, reg_ids = {}, {}
EJ = {}


def guardar_hist(i_s, cara, cfg, lector, cond, mapa, regiones, off=0):
    for rn, rm in regiones.items():
        m = mapa[rm[off:off + mapa.shape[0], off:off + mapa.shape[1]]] if off else mapa[rm]
        REG["sitio"].append(i_s)
        REG["cara"].append(0 if cara == "R" else 1)
        REG["cfg"].append("abcd".index(cfg))
        REG["lector"].append(lector)
        REG["cond"].append(cond_ids.setdefault(cond, len(cond_ids)))
        REG["region"].append(reg_ids.setdefault(rn, len(reg_ids)))
        REG["hist"].append(C.hist64(m))


def regiones_de(F_):
    """F_: huella (Q, Q) en el cuadro -> mascaras en el recorte."""
    Fm = np.zeros((CR, CR), bool)
    Fm[SQ, SQ] = F_
    sq = np.zeros((CR, CR), bool)
    sq[SQ, SQ] = True
    anillo = ndi.binary_dilation(sq, iterations=16) & ~ndi.binary_dilation(Fm, iterations=8)
    return Fm, anillo


SQM = np.zeros((CR, CR), bool)
SQM[SQ, SQ] = True
LEJOS = np.zeros((CR, CR), bool)
LEJOS[144:432, 144:432] = True
LEJOS &= ~ndi.binary_dilation(SQM, iterations=48)

t_ini = time.time()
cov = []
import zlib
SEM_K = zlib.crc32(k.encode()) % 1000


def ventana_de(St, cen, lo, cfg, ctx=0):
    s = ven[cfg][1]
    idx = np.clip(np.arange(cen - 8 - ctx, cen + 9 + ctx) - lo, 0, St.shape[0] - 1)
    return np.ascontiguousarray(St[idx] if s > 0 else St[idx[::-1]])


def cfgs_de(cara, cond, nom=None):
    cf = CFG_CARA[cara]
    if cond.startswith("s_") and cond != "s_ref":
        return cf[:1]
    return cf


for i_s, (cy, cx, clase) in enumerate(sitios):
    t0 = time.time()
    rng = np.random.default_rng(40_000 + 97 * i_s + SEM_K)
    ys, xs = slice(cy - CR // 2, cy + CR // 2), slice(cx - CR // 2, cx + CR // 2)
    Cfull = np.asarray(S[:, ys, xs])
    cvs = dict(sitio=i_s, cy=cy, cx=cx, clase=clase)
    WIN, WSL, regiones = {}, {}, {}
    assert L >= 21
    for cara in ("R", "V"):
        s = SENT[cara]
        cen = ven[CFG_CARA[cara][0]][0]
        lo, hi = max(0, cen - 21), min(L, cen + 22)
        Cr0 = Cfull[lo:hi].astype(np.float32)
        Lc = hi - lo
        fF = fR if cara == "R" else fV
        jj = np.clip(np.rint(fF[ys, xs] + (L - 1) / 2.0).astype(np.int64) - lo, 0, Lc - 1)
        fr = [((np.take_along_axis(Cr0[:, SQ, SQ], np.clip(jj[SQ, SQ] + s * kk, 0, Lc - 1)[None], 0)[0] < U["T40"])).mean()
              for kk in (1, 2, 3)]
        cvs[f"aire_{cara}"] = float(np.mean(fr))
        cvs[f"cara_{cara}_off"] = float(np.median(fF[cy - h2:cy + h2, cx - h2:cx + h2]))
        vv = Cr0[:, 144:432, 144:432]
        pap = vv[vv >= U["T55"]]
        med_p, mad_p = float(np.median(pap)), float(1.4826 * np.median(np.abs(pap - np.median(pap))))
        regs = {"sq": SQM, "lejos": LEJOS}

        def poner(cond, X):
            X8 = a_u8(X)
            WIN[(cara, cond)] = {cfg: ventana_de(X8, cen, lo, cfg) for cfg in cfgs_de(cara, cond)[:1]} if cond in V5C else {}
            if False:
                WSL[(cara, cond)] = ventana_de(X8, cen, lo, CFG_CARA[cara][0], ctx=12)[:, 128:448, 128:448]
            if i_s < A.ejemplos and cond in ("base", "hF", "pF", "hown", "s_ref", "tinta", "hZ"):
                EJ[f"s{i_s}_{cara}_ct_{cond}"] = np.stack([np.take_along_axis(X8[:, 144:432, 144:432], np.clip(
                    jj[144:432, 144:432] + s * kk, 0, Lc - 1)[None], 0)[0] for kk in (-1, 0, 1, 2, 3)])

        poner("base", Cr0)
        for tag_t, lista in (("F", TF), ("Z", TZ)):
            it = lista[rng.integers(len(lista))]
            j = int(rng.integers(len(it[1])))
            jc = int(rng.integers(len(it[3])))
            M, V, Vc, qd = it[1][j], it[2][j], it[3][jc], it[4]
            cvs[f"don_{cara}{tag_t}"] = f"{it[0]}#{j}#c{jc}"
            Fm, an = regiones_de(M.any(0))
            regs[f"F{tag_t}"], regs[f"an{tag_t}"] = Fm, an
            X = Cr0.copy()
            aplicar(X, jj, s, M, mapear(V, qd, qR), range(1, K + 1))
            poner(f"h{tag_t}", X)
            X = Cr0.copy()
            aplicar(X, jj, s, M, mapear(Vc, qd, qR), range(1, K + 1))
            poner(f"p{tag_t}", X)
            if tag_t == "F":
                X = Cr0.copy()
                aplicar(X, jj, s, M, med_p + mad_p * (campo_ruido(rng, M.shape) * 2 - 1), range(1, K + 1))
                poner("plisa", X)
                D3 = np.repeat(ndi.binary_dilation(M.any(0), iterations=3)[None], K, 0)
                X = Cr0.copy()
                aplicar(X, jj, s, D3, mapear(V, qd, qR), range(1, K + 1))
                poner("hT2", X)
                X = Cr0.copy()
                aplicar(X, jj, s, D3, mapear(Vc, qd, qR), range(1, K + 1))
                poner("pT2", X)
        jo = int(rng.integers(len(own["M"])))
        Mo, Vo, Vb = own["M"][jo], own["V"][jo], own["Vcuerpo"][jo]
        cvs[f"own_{cara}"] = jo
        Fm, an = regiones_de(Mo.any(0))
        regs["Fown"], regs["anown"] = Fm, an
        X = Cr0.copy()
        aplicar(X, jj, s, Mo, Vo.astype(np.float32), range(1, K + 1))
        poner("hown", X)
        X = Cr0.copy()
        aplicar(X, jj, s, Mo, Vb.astype(np.float32), range(1, K + 1))
        poner("pown", X)
        if cara == "R" and len(celdas_tinta):
            ty, tx = celdas_tinta[rng.integers(len(celdas_tinta))]
            tys, txs = slice(ty - h2, ty + h2), slice(tx - h2, tx + h2)
            mt = ink_full[tys, txs]
            jt = np.clip(np.rint(fR[tys, txs] + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
            kks = list(range(-4, 5))
            St_t = np.asarray(S[:, tys, txs])
            Vt = np.stack([np.take_along_axis(St_t, np.clip(jt + kk, 0, L - 1)[None], 0)[0] for kk in kks]).astype(np.float32)
            oy, ox, _ = sitios[(i_s + 1) % len(sitios)]
            oys, oxs = slice(oy - h2, oy + h2), slice(ox - h2, ox + h2)
            jo2 = np.clip(np.rint(fR[oys, oxs] + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
            St_o = np.asarray(S[:, oys, oxs])
            Vpt = np.stack([np.take_along_axis(St_o, np.clip(jo2 + kk, 0, L - 1)[None], 0)[0] for kk in kks]).astype(np.float32)
            Mt = np.repeat(mt[None], len(kks), 0)
            Fm, an = regiones_de(mt)
            regs["Ftinta"], regs["antinta"] = Fm, an
            cvs["tinta_frac"] = float(mt.mean())
            X = Cr0.copy()
            aplicar(X, jj, s, Mt, Vt, kks)
            poner("tinta", X)
            X = Cr0.copy()
            aplicar(X, jj, s, Mt, Vpt, kks)
            poner("ptinta", X)
        if not A.sin_sinteticos:
            base_g = rng.standard_normal((Q, Q)).astype(np.float32)
            rv = np.random.default_rng(int(rng.integers(1 << 30)))
            for nom_s, p in ():
                M, V, kks = sintetico(base_g, p["h"], p["d"], p["c"], p["ell"], p["E"], p["lado"], rv)
                Fm, an = regiones_de(M.any(0))
                regs[f"F{nom_s}"] = Fm
                if nom_s == "s_ref":
                    regs["ans_ref"] = an
                X = Cr0.copy()
                aplicar(X, jj, s, M, V, kks)
                poner(nom_s, X)
                if nom_s == "s_ref":
                    Vp = np.stack([np.interp(campo_ruido(rv, (Q, Q)) * 100, np.linspace(0, 100, 201), q_pap)
                                   for _ in range(p["h"])]).astype(np.float32)
                    X = Cr0.copy()
                    aplicar(X, jj, s, M, Vp, kks)
                    poner("s_plac", X)
        regiones[cara] = regs
        if i_s < A.ejemplos:
            EJ[f"s{i_s}_{cara}_huellaF"] = regs["FF"][144:432, 144:432]
            EJ[f"s{i_s}_{cara}_huellaown"] = regs["Fown"][144:432, 144:432]
            if "Ftinta" in regs:
                EJ[f"s{i_s}_{cara}_huellatinta"] = regs["Ftinta"][144:432, 144:432]
    cov.append(cvs)
    del Cfull

    def regs_para(cara, cond):
        r = regiones[cara]
        sel = {"sq": r["sq"], "lejos": r["lejos"]} if cond in ("hF", "pF") else {"sq": r["sq"]}
        if cond == "base":
            return dict(r)
        for key, pre in (("F", ("hF", "pF", "plisa", "hT2", "pT2")), ("Z", ("hZ", "pZ")), ("own", ("hown", "pown")),
                         ("tinta", ("tinta", "ptinta"))):
            if cond in pre:
                sel[f"F{key}"] = r[f"F{key}"]
                sel[f"an{key}"] = r[f"an{key}"]
        if cond.startswith("s_"):
            nm = "s_ref" if cond == "s_plac" else cond
            sel[f"F{nm}"] = r[f"F{nm}"]
            if nm == "s_ref":
                sel["ans_ref"] = r["ans_ref"]
        return sel

    for nom, Lr in LECT.items():
        if nom in LENTOS:
            jobs = [(c_, CFG_CARA[c_][0], cd) for (c_, cd) in WSL]
            mapas = Lr.leer([WSL[(c_, cd)] for (c_, _, cd) in jobs], [20.0] * len(jobs), um)
            sub = slice(128, 448)
            for (c_, cfg, cd), mp in zip(jobs, mapas):
                guardar_hist(i_s, c_, cfg, nom, cd, mp, {q_: v[sub, sub] for q_, v in regs_para(c_, cd).items()})
                if i_s < A.ejemplos and cd in ("base", "hF", "pF"):
                    EJ[f"s{i_s}_{c_}_{cfg}_{nom}_{cd}"] = mp[16:304, 16:304]
            continue
        sin_sint = nom in ("s43_020k_r40", "trace-v3B")
        jobs = [(c_, cfg, cd) for (c_, cd), dd in WIN.items() for cfg in dd
                if not (sin_sint and cd.startswith("s_"))]
        mapas, params = Lr.leer([WIN[(c_, cd)][cfg] for (c_, cfg, cd) in jobs], devolver_params=True, cfgs=[j[1] for j in jobs], conds=[j[2] for j in jobs])
        pbase = {(c_, cfg): params[i] for i, (c_, cfg, cd) in enumerate(jobs) if cd == "base"}
        for (c_, cfg, cd), mp in zip(jobs, mapas):
            guardar_hist(i_s, c_, cfg, nom, cd, mp, regs_para(c_, cd))
            if i_s < A.ejemplos and cd in ("base", "hF", "pF", "hZ", "hown", "pown", "tinta", "ptinta", "s_ref",
                                             "s_plac", "plisa", "hT2"):
                EJ[f"s{i_s}_{c_}_{cfg}_{nom}_{cd}"] = mp[144:432, 144:432]
        extra = [(c_, cfg, cd, op) for (c_, cd), dd in WIN.items() if False for cfg in dd
                 for op in ("perm",)]
        recs, cong = [], []
        for (c_, cfg, cd, op) in extra:
            w = WIN[(c_, cd)][cfg]
            if op == "perm":
                recs.append(np.ascontiguousarray(w[perm17]))
                cong.append(None)
            else:
                recs.append(w)
                cong.append(pbase[(c_, cfg)])
        mapas = Lr.leer(recs, congelar=cong, cfgs=[e[1] for e in extra], conds=[e[2] + "_" + e[3] for e in extra])
        for (c_, cfg, cd, op), mp in zip(extra, mapas):
            guardar_hist(i_s, c_, cfg, nom, f"{cd}_{op}", mp, {q_: v_ for q_, v_ in regs_para(c_, cd).items() if q_ != "lejos"})
            if i_s < A.ejemplos and cd == "hF":
                EJ[f"s{i_s}_{c_}_{cfg}_{nom}_{cd}_{op}"] = mp[144:432, 144:432]
    C.log(f"  sitio {i_s} ({clase}) {time.time() - t0:.1f}s, registros {len(REG['hist'])}", LOG)
    if (i_s + 1) % 10 == 0 or i_s == len(sitios) - 1:
        np.savez_compressed(O / f"iny_{TAG}.npz", **{q_: np.array(v) for q_, v in REG.items()},
                            conds=json.dumps(cond_ids), regs=json.dumps(reg_ids), cov=json.dumps(cov))
np.savez_compressed(O / f"ejemplos_{TAG}.npz", **EJ)
C.log(f"FIN {k} {TAG}: {len(sitios)} sitios en {time.time() - t_ini:.0f}s", LOG)
