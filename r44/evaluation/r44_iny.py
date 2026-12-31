"""r44: ventanas de inyeccion por sitio = procedimiento de fase0/scripts/f0_iny.py (que a su vez es r40_inyectar.py
sin cambios en el CT), reorganizado como clase para leerlo con un solo lector cada vez.

Copiado sin cambios de f0_iny.py: cuantiles, mapear, aplicar, a_u8, regiones_de, ventana_de, la seleccion de
plantillas (banda pedida, orden de glob), las semillas por sitio (40_000 + 97 i + crc32(clave) % 1000) y el orden
de TODAS las extracciones del generador (aunque se pida un subconjunto de ventanas, se hacen las mismas llamadas a
rng en el mismo orden, asi que las ventanas pedidas son identicas a las de fase 0).
Diferencias declaradas: (1) solo se materializan las ventanas pedidas (`conds`); (2) no se calcula el riesgo de
hueco (gap_risk) de cada ventana, que solo usaba el veto de fase 0 y no entra en E1-E6.
"""
import json
import zlib

import numpy as np
from scipy import ndimage as ndi

import r44_ev_comun as F

K, Q, CR = 8, 96, 576
h2 = Q // 2
SQ = slice(CR // 2 - h2, CR // 2 + h2)
C0 = slice(144, 432)                     # recorte guardado (288 x 288)
CFG_CARA = {"R": "a", "V": "c"}
SENT = {"R": +1, "V": -1}
TODAS = {"R": ("base", "hF", "pF", "hZ", "pZ", "hT2", "pT2", "hown", "pown", "tinta", "ptinta", "base_perm", "hF_perm"),
         "V": ("base", "hF", "pF", "hZ", "pZ", "hT2", "pT2", "hown", "pown", "base_perm", "hF_perm")}
LIGERA = {"R": ("base", "hF", "pF"), "V": ("base", "hF", "pF")}

# condiciones y regiones = COND de f0_val.sitios()
COND = {"Ra": [("base", "FF"), ("hF", "FF"), ("pF", "FF"), ("hZ", "FZ"), ("pZ", "FZ"), ("base", "FZ"),
               ("hown", "Fown"), ("pown", "Fown"), ("hT2", "FF"), ("pT2", "FF"), ("tinta", "Ftinta"),
               ("ptinta", "Ftinta"), ("base", "Ftinta"), ("base_perm", "FF"), ("hF_perm", "FF"),
               ("hF", "anF"), ("pF", "anF")],
        "Vc": [("base", "FF"), ("hF", "FF"), ("pF", "FF"), ("hZ", "FZ"), ("pZ", "FZ"), ("base", "FZ"),
               ("hown", "Fown"), ("pown", "Fown"), ("hT2", "FF"), ("pT2", "FF"), ("base_perm", "FF"),
               ("hF_perm", "FF"), ("hF", "anF"), ("pF", "anF")]}


def claves_hist(conds):
    """lista de (cc, cond, reg) cuyas ventanas estan en `conds` (dict cara -> tupla)."""
    out = []
    for cc, lst in COND.items():
        for cond, reg in lst:
            if cond in conds[cc[0]]:
                out.append((cc, cond, reg))
    return out


def mapear(v, qs, qd):
    return np.interp(v.astype(np.float32), qs, qd).astype(np.float32)


def aplicar(Cr, jF, s, M, V, kks, sigma=1.0):
    """= r40_inyectar.aplicar (copia de f0_iny.aplicar)"""
    P = 4
    Lc = Cr.shape[0]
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
        jj = np.clip(jF[ys, ys] + s * kk, 0, Lc - 1)
        sub = Cr[:, ys, ys]
        cur = np.take_along_axis(sub, jj[None], 0)[0]
        new = (1 - a) * cur + a * vb
        np.put_along_axis(sub, jj[None], new[None], 0)


def a_u8(Cr):
    return np.clip(np.rint(Cr), 0, 255).astype(np.uint8)


def regiones_de(F_):
    Fm = np.zeros((CR, CR), bool)
    Fm[SQ, SQ] = F_
    sq = np.zeros((CR, CR), bool)
    sq[SQ, SQ] = True
    anillo = ndi.binary_dilation(sq, iterations=16) & ~ndi.binary_dilation(Fm, iterations=8)
    return Fm, anillo


def cuantiles(Sx, valid, n=1001, paso=3):
    v = Sx[:, ::paso, ::paso][:, valid[::paso, ::paso]]
    v = v[v > 0]
    return np.percentile(v, np.linspace(0, 100, n))


class Inyector:
    def __init__(self, clave, banda, r40v=None, propios=True):
        r40v = F.R40V if r40v is None else r40v
        k = self.k = clave
        D = r40v / "datos" / k
        O = r40v / "res" / k
        self.banda = banda
        self.prep = prep = json.loads((O / "preparar.json").read_text())
        self.S = S = np.load(D / "pila.npy", mmap_mode="r")
        self.L = S.shape[0]
        self.ven = {c: tuple(v) for c, v in prep["ventanas"].items()}
        camp = np.load(O / "campos.npz")
        self.fR, self.fV = camp["fR"], camp["fV"]
        self.U = prep["umbrales"]
        S4 = np.asarray(S[:, ::4, ::4])
        self.qR = cuantiles(S4, S4.max(0) > 0, paso=1)
        del S4
        TF, TZ = [], []
        for f in sorted((r40v / "res" / "donantes_1203").glob(f"{banda}_*_w*.npz")):
            z = np.load(f)
            if len(z["M"]) == 0 or len(z["Mc"]) == 0:
                continue
            item = (f.stem, z["M"], z["V"], z["Vc"], z["q"])
            (TF if str(z["grupo"]) == "fuerte" else TZ).append(item)
        assert TF and TZ, (len(TF), len(TZ))
        self.TF, self.TZ = TF, TZ
        own = np.load(O / "plantillas_propias.npz")
        self.own = {kk: own[kk] for kk in ("M", "V", "Vcuerpo")}
        self.celdas_tinta = np.load(O / "celdas_tinta.npy")
        E = np.load(D / "etiquetas.npz")
        self.ink_full = E["ink"] > 127
        self.perm17 = F.m185().perm_fija(17)
        self.sitios = prep["sitios"]
        self.SEM_K = zlib.crc32(k.encode()) % 1000
        self.SQM = np.zeros((CR, CR), bool)
        self.SQM[SQ, SQ] = True

    def info(self):
        return dict(clave=self.k, banda=self.banda, n_sitios=len(self.sitios),
                    fuertes=[t[0] for t in self.TF], azar=[t[0] for t in self.TZ],
                    propias=int(len(self.own["M"])), T40=self.U["T40"], ventanas=self.ven)

    def ventana_de(self, St, cen, lo, cfg):
        s = self.ven[cfg][1]
        idx = np.clip(np.arange(cen - 8, cen + 9) - lo, 0, St.shape[0] - 1)
        return np.ascontiguousarray(St[idx] if s > 0 else St[idx[::-1]])

    def sitio(self, i_s, conds=None):
        """ventanas (cara, cond) -> uint8 (17, 576, 576) en orden de lectura, regiones por cara (recorte C0) y
        covariables. `conds`: dict cara -> tupla de condiciones a materializar (None = todas)."""
        conds = TODAS if conds is None else conds
        S, L, U, ven = self.S, self.L, self.U, self.ven
        TF, TZ, own, qR = self.TF, self.TZ, self.own, self.qR
        fR, fV, prep = self.fR, self.fV, self.prep
        cy, cx, clase = self.sitios[i_s]
        rng = np.random.default_rng(40_000 + 97 * i_s + self.SEM_K)
        ys, xs = slice(cy - CR // 2, cy + CR // 2), slice(cx - CR // 2, cx + CR // 2)
        Cfull = np.asarray(S[:, ys, xs])
        cvs = dict(sitio=i_s, cy=cy, cx=cx, clase=clase)
        WIN = {}
        REG = {}
        for cara in ("R", "V"):
            quiero = set(conds[cara])
            s = SENT[cara]
            cfg = CFG_CARA[cara]
            cen = ven[cfg][0]
            lo, hi = max(0, cen - 21), min(L, cen + 22)
            Cr0 = Cfull[lo:hi].astype(np.float32)
            Lc = hi - lo
            fF = fR if cara == "R" else fV
            jj = np.clip(np.rint(fF[ys, xs] + (L - 1) / 2.0).astype(np.int64) - lo, 0, Lc - 1)
            fr = [((np.take_along_axis(Cr0[:, SQ, SQ], np.clip(jj[SQ, SQ] + s * kk, 0, Lc - 1)[None], 0)[0]
                    < U["T40"])).mean() for kk in (1, 2, 3)]
            cvs[f"aire_{cara}"] = float(np.mean(fr))
            regs = {"sq": self.SQM}

            def poner(cond, X):
                WIN[(cara, cond)] = self.ventana_de(a_u8(X), cen, lo, cfg)

            def hace(cond):
                return cond in quiero or (cond in ("base", "hF") and f"{cond}_perm" in quiero)

            if hace("base"):
                poner("base", Cr0)
            for tag_t, lista in (("F", TF), ("Z", TZ)):
                it = lista[rng.integers(len(lista))]
                j = int(rng.integers(len(it[1])))
                jc = int(rng.integers(len(it[3])))
                M, V, Vc, qd = it[1][j], it[2][j], it[3][jc], it[4]
                cvs[f"don_{cara}{tag_t}"] = f"{it[0]}#{j}#c{jc}"
                Fm, an = regiones_de(M.any(0))
                regs[f"F{tag_t}"], regs[f"an{tag_t}"] = Fm, an
                if hace(f"h{tag_t}"):
                    X = Cr0.copy()
                    aplicar(X, jj, s, M, mapear(V, qd, qR), range(1, K + 1))
                    poner(f"h{tag_t}", X)
                if hace(f"p{tag_t}"):
                    X = Cr0.copy()
                    aplicar(X, jj, s, M, mapear(Vc, qd, qR), range(1, K + 1))
                    poner(f"p{tag_t}", X)
                if tag_t == "F":
                    D3 = np.repeat(ndi.binary_dilation(M.any(0), iterations=3)[None], K, 0)
                    regs["FT2"], regs["anT2"] = regiones_de(D3[0])
                    if hace("hT2"):
                        X = Cr0.copy()
                        aplicar(X, jj, s, D3, mapear(V, qd, qR), range(1, K + 1))
                        poner("hT2", X)
                    if hace("pT2"):
                        X = Cr0.copy()
                        aplicar(X, jj, s, D3, mapear(Vc, qd, qR), range(1, K + 1))
                        poner("pT2", X)
            jo = int(rng.integers(len(own["M"])))
            Mo, Vo, Vb = own["M"][jo], own["V"][jo], own["Vcuerpo"][jo]
            cvs[f"own_{cara}"] = jo
            regs["Fown"], regs["anown"] = regiones_de(Mo.any(0))
            if hace("hown"):
                X = Cr0.copy()
                aplicar(X, jj, s, Mo, Vo.astype(np.float32), range(1, K + 1))
                poner("hown", X)
            if hace("pown"):
                X = Cr0.copy()
                aplicar(X, jj, s, Mo, Vb.astype(np.float32), range(1, K + 1))
                poner("pown", X)
            if cara == "R" and len(self.celdas_tinta):
                ty, tx = self.celdas_tinta[rng.integers(len(self.celdas_tinta))]
                tys, txs = slice(ty - h2, ty + h2), slice(tx - h2, tx + h2)
                mt = self.ink_full[tys, txs]
                regs["Ftinta"], regs["antinta"] = regiones_de(mt)
                cvs["tinta_frac"] = float(mt.mean())
                if hace("tinta") or hace("ptinta"):
                    jt = np.clip(np.rint(fR[tys, txs] + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
                    kks = list(range(-4, 5))
                    St_t = np.asarray(S[:, tys, txs])
                    Vt = np.stack([np.take_along_axis(St_t, np.clip(jt + kk, 0, L - 1)[None], 0)[0]
                                   for kk in kks]).astype(np.float32)
                    oy, ox, _ = prep["sitios"][(i_s + 1) % len(prep["sitios"])]
                    oys, oxs = slice(oy - h2, oy + h2), slice(ox - h2, ox + h2)
                    jo2 = np.clip(np.rint(fR[oys, oxs] + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
                    St_o = np.asarray(S[:, oys, oxs])
                    Vpt = np.stack([np.take_along_axis(St_o, np.clip(jo2 + kk, 0, L - 1)[None], 0)[0]
                                    for kk in kks]).astype(np.float32)
                    Mt = np.repeat(mt[None], len(kks), 0)
                    if hace("tinta"):
                        X = Cr0.copy()
                        aplicar(X, jj, s, Mt, Vt, kks)
                        poner("tinta", X)
                    if hace("ptinta"):
                        X = Cr0.copy()
                        aplicar(X, jj, s, Mt, Vpt, kks)
                        poner("ptinta", X)
            REG[cara] = {rn: rm[C0, C0] for rn, rm in regs.items()}
        del Cfull
        for cara in ("R", "V"):
            for cd in ("base", "hF"):
                if f"{cd}_perm" in conds[cara]:
                    WIN[(cara, f"{cd}_perm")] = np.ascontiguousarray(WIN[(cara, cd)][self.perm17])
        # solo lo pedido (base/hF pueden haberse hecho solo para su version permutada)
        WIN = {kc: v for kc, v in WIN.items() if kc[1] in conds[kc[0]]}
        return WIN, REG, cvs
