#!/usr/bin/env python
"""r44: generador de negativos duros 2x2 {hueco, placebo} x {sin tinta, con tinta} para el entrenador oficial.

Diseño (PLAN r42 3.4 + PREREG r44 desvío 3):
  * Receptores: recortes de hasta 2048x2048 de segmentos de ENTRENAMIENTO (reader-v2-labels), en sus 21 capas
    centrales locales (sv/<obj>/<seg>/sv.zarr). Configuración (a) del atlas: cara recto, capas cara + k (k >= 1).
  * Sitios de 96 px separados >= 192 px: sin tinta (sin tinta a <= 40 px, supervisado) o sobre tinta
    (fracción de tinta 0.15-0.7 en el cuadro, supervisado).
  * Celdas: hueco/sin tinta 800 (1203 banda A 400, propio 200, sintético 200); placebo/sin tinta 300; hueco/tinta
    300; placebo/tinta 200 (placebos y huecos sobre tinta con las mismas proporciones de origen 2:1:1).
  * Placebo = misma máscara y mezcla con papiro: 1203 -> cuadro de contacto del mismo donante (Vc, como r40);
    propio -> cuadro de contacto del mismo rollo; sintético -> campo de papiro del receptor.
  * Variedad (semilla por sitio): sigma del borde U(0.5, 2) px, 30 % trasplante de banda completa (máscara dilatada
    3 px en las K capas, T2 de r40), volteo/rotación de la plantilla, <= 4 usos por plantilla.
  * Etiquetas: la tinta original intacta (0 en los sitios sin tinta); supervisión original restringida a la
    vecindad (48 px) de los sitios, para que las teselas del cupo HN contengan sitios.
Salida: <out>/segs/<id>/{sv.zarr, <id>_inklabels.zarr, <id>_supervision_mask.zarr, sitios.json}, <out>/dataset.json
(bloque `datasets` para r44_config.py) y <out>/manifest.json.
"""
import argparse
import csv
import glob
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Blosc
from scipy import ndimage as ndi
from scipy.special import ndtr

sys.path.insert(0, "work/r40_confirmacion/scripts")
import r40_comun as C  # noqa: E402  solo lectura: picos, caras, cuantiles

R44 = Path("work/r44_train")
K, Q, CROP = 8, 96, 2048
CODEC = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
LAB_CODEC = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)
CELDAS = {"gap_noink": 800, "plac_noink": 300, "gap_ink": 300, "plac_ink": 200}
ORIGEN = {"gap_noink": {"a1203": 400, "own": 200, "synth": 200}}
for c in ("plac_noink", "gap_ink", "plac_ink"):
    n = CELDAS[c]
    ORIGEN[c] = {"a1203": n // 2, "own": n // 4, "synth": n - n // 2 - n // 4}


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def leer_sv(obj, seg, ys=slice(None), xs=slice(None)):
    a = zarr.open_array(str(R44 / "sv" / obj / seg / "sv.zarr" / "0"), mode="r")
    return np.asarray(a[:, ys, xs])


def leer_lab(obj, seg, kind, ys=slice(None), xs=slice(None)):
    a = zarr.open_array(str(R44 / "labels/reader-v2-labels" / obj / seg / f"{seg}_{kind}.zarr" / "0"), mode="r")
    return np.asarray(a[a.shape[0] // 2, ys, xs]) > 127


def uf(x, n):
    return ndi.uniform_filter(x.astype(np.float32), n, mode="constant")


# ----------------------------------------------------------------------------- receptores
def candidatos_recorte(obj, seg, paso=8):
    """Recortes de CROP alineados a 512 px con su capacidad estimada (sitios sin tinta / con tinta)."""
    sup = leer_lab(obj, seg, "supervision_mask")
    ink = leer_lab(obj, seg, "inklabels")
    s, i = sup[::paso, ::paso], ink[::paso, ::paso]
    q = Q // paso
    lejos = uf(ndi.binary_dilation(i, iterations=max(1, 40 // paso)), q) == 0
    ok_n = lejos & (uf(s, q) >= 0.95)
    fi = uf(i, q)
    ok_i = (fi >= 0.15) & (fi <= 0.7) & (uf(s, q) >= 0.6)
    H, W = sup.shape
    out = []
    for y0 in range(0, max(1, H - CROP + 1), 512):
        for x0 in range(0, max(1, W - CROP + 1), 512):
            sl = (slice(y0 // paso, (y0 + CROP) // paso), slice(x0 // paso, (x0 + CROP) // paso))
            out.append(dict(obj=obj, seg=seg, y0=y0, x0=x0, h=min(CROP, H - y0), w=min(CROP, W - x0),
                            cap_n=float(ok_n[sl].mean()), cap_i=float(ok_i[sl].mean())))
    return out


# ----------------------------------------------------------------------------- inyección (= r40/f0 aplicar)
def aplicar(Cr, jF, cy, cx, M, V, kks, sigma):
    P = int(np.ceil(3 * sigma)) + 1
    Lc = Cr.shape[0]
    S = M.shape[-1]
    y0, x0 = cy - S // 2 - P, cx - S // 2 - P
    sub = Cr[:, y0:y0 + S + 2 * P, x0:x0 + S + 2 * P]
    jw = jF[y0:y0 + S + 2 * P, x0:x0 + S + 2 * P]
    for i, kk in enumerate(kks):
        m = M[i]
        if not m.any():
            continue
        mp = np.zeros((S + 2 * P, S + 2 * P), np.float32)
        mp[P:-P, P:-P] = m
        vp = np.zeros_like(mp)
        vp[P:-P, P:-P] = np.where(m, V[i], 0)
        a = np.maximum(ndi.gaussian_filter(mp, sigma), mp)
        num = ndi.gaussian_filter(vp, sigma)
        den = ndi.gaussian_filter(mp, sigma)
        vb = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0)
        vb[mp > 0] = vp[mp > 0]
        jj = np.clip(jw + kk, 0, Lc - 1)
        cur = np.take_along_axis(sub, jj[None], 0)[0]
        np.put_along_axis(sub, jj[None], ((1 - a) * cur + a * vb)[None], 0)


def mapear(v, qs, qd):
    return np.interp(v.astype(np.float32), qs, qd).astype(np.float32)


def campo_cuantiles(rng, shape, qs, sigma=0.8):
    g = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)
    g /= max(float(g.std()), 1e-6)
    return np.interp(ndtr(g) * 100, np.linspace(0, 100, len(qs)), qs).astype(np.float32)


def orientar(arrs, k, flip):
    out = []
    for a in arrs:
        b = np.rot90(a, k, axes=(-2, -1))
        if flip:
            b = b[..., ::-1]
        out.append(np.ascontiguousarray(b))
    return out


# ----------------------------------------------------------------------------- bancos de plantillas
class Banco:
    """Plantillas (M, V hueco; Vc contacto) con conteo de usos (<= 4)."""

    def __init__(self, items, rng, max_usos=4):
        self.items = items
        self.usos = np.zeros(len(items), np.int64)
        self.rng = rng
        self.max = max_usos

    def tomar(self):
        libres = np.nonzero(self.usos < self.max)[0]
        if len(libres) == 0:
            raise RuntimeError("banco agotado")
        mn = self.usos[libres].min()
        cand = libres[self.usos[libres] == mn]
        i = int(self.rng.choice(cand))
        self.usos[i] += 1
        return i, self.items[i]


def banco_1203A(rng):
    items = []
    for f in sorted(glob.glob(str(R44 / "donantes_A" / "A_cw_30000_w*.npz"))):
        z = np.load(f)
        if len(z["M"]) == 0 or len(z["Mc"]) == 0:
            continue
        for j in range(len(z["M"])):
            jc = j % len(z["Mc"])
            items.append(dict(id=f"1203A:{Path(f).stem}#{j}#c{jc}", M=z["M"][j], V=z["V"][j], Vc=z["Vc"][jc], q=z["q"]))
    return Banco(items, rng)


def banco_propio(obj, seg, ys, xs, rng, nmax=40):
    """Huecos naturales y contactos del propio rollo (otra zona): misma regla de r40 sobre las 21 capas locales."""
    S = leer_sv(obj, seg, ys, xs)
    valid = S.max(0) > 0
    if valid.sum() < 1e6:
        return []
    L, H, W = S.shape
    U = C.picos(S, valid)
    fR, _, ci = C.caras(S, np.arange(L) - (L - 1) / 2.0, valid)
    jR = np.clip(np.rint(fR + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
    aire = np.zeros((H, W), np.float32)
    for kk in (1, 2, 3):
        v = np.take_along_axis(S, np.clip(jR + kk, 0, L - 1)[None], 0)[0]
        aire += (v < U["T40"]) & (v > 0)
    aire /= 3
    fa, vv = uf(aire, Q), uf(valid, Q)
    g = np.zeros((H, W), bool)
    g[48:H - 48:48, 48:W - 48:48] = True
    base = g & (vv >= 0.99)
    q = C.cuantiles(S, valid)
    res = {}
    for nom, ok in (("hueco", base & (fa >= 0.15) & (fa <= 0.6)), ("contacto", base & (fa <= 0.05))):
        yy, xx = np.nonzero(ok)
        sel = []
        for i in rng.permutation(len(yy)):
            if all(max(abs(yy[i] - a), abs(xx[i] - b)) >= Q for a, b in sel):
                sel.append((int(yy[i]), int(xx[i])))
            if len(sel) >= nmax:
                break
        lst = []
        for cy, cx in sel:
            s_ = (slice(cy - 48, cy + 48), slice(cx - 48, cx + 48))
            mk = np.zeros((K, Q, Q), bool)
            vl = np.zeros((K, Q, Q), np.uint8)
            for kk in range(1, K + 1):
                v = np.take_along_axis(S[:, s_[0], s_[1]], np.clip(jR[s_] + kk, 0, L - 1)[None], 0)[0]
                mk[kk - 1] = (v < U["T40"]) & (v > 0)
                vl[kk - 1] = v
            lst.append((mk, vl, (cy + (ys.start or 0), cx + (xs.start or 0))))
        res[nom] = lst
    out = []
    for j, (mk, vl, pos) in enumerate(res["hueco"]):
        # en rollos sin zonas de contacto (0139, 0500P2, 0814: aire delante de la cara casi siempre) el placebo
        # usa el campo de papiro del receptor (Vc = None), como el sintético
        vc = res["contacto"][j % len(res["contacto"])][1] if res["contacto"] else None
        out.append(dict(id=f"own:{obj}/{seg}@{pos[0]},{pos[1]}", M=mk, V=vl, Vc=vc, q=q))
    return out


# ----------------------------------------------------------------------------- sitios
def sitios(ink, sup, valid, okface, rng, spacing=192, crop=256, margin=40):
    H, W = ink.shape
    near = uf(ndi.binary_dilation(ink, iterations=margin), Q) > 0
    vcrop = uf(valid, crop) >= 0.98
    fs = uf(sup, Q)
    fo = uf(okface, Q) >= 0.6
    fi = uf(ink, Q)
    g = np.zeros((H, W), bool)
    g[crop // 2:H - crop // 2 + 1:Q // 2, crop // 2:W - crop // 2 + 1:Q // 2] = True
    ok_n = g & ~near & vcrop & (fs >= 0.95) & fo
    ok_i = g & (fi >= 0.15) & (fi <= 0.7) & vcrop & (fs >= 0.6) & fo
    cand = [(int(y), int(x), "noink") for y, x in zip(*np.nonzero(ok_n))] + \
           [(int(y), int(x), "ink") for y, x in zip(*np.nonzero(ok_i))]
    out = []
    for i in rng.permutation(len(cand)):
        y, x, t = cand[i]
        if all(max(abs(y - a), abs(x - b)) >= spacing for a, b, _ in out):
            out.append((y, x, t))
    return out


def escribir_zarr(path, arr, codec, chunks):
    g = zarr.open_group(str(path), mode="w", zarr_format=2)
    a = g.create_array("0", shape=arr.shape, chunks=chunks, dtype="u1", compressors=codec, fill_value=0,
                       chunk_key_encoding={"name": "v2", "separator": "/"})
    a[...] = arr
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R44 / "hn/train"))
    ap.add_argument("--n-recortes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=44)
    ap.add_argument("--escala", type=float, default=1.0, help="fracción de los 1,600 sitios (piloto: 0.05)")
    ap.add_argument("--manifest", default=str(R44 / "labels/manifest.csv"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "segs").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = [r for r in csv.DictReader(open(a.manifest)) if r["object"] != "0172"
            and (R44 / "sv" / r["object"] / r["segment"] / "done.json").exists()]
    log(f"{len(rows)} segmentos disponibles")
    # 1. recortes candidatos y elección (como mucho uno por segmento, repartidos por rollo)
    cn, ci_ = [], []
    for r in rows:
        cs = candidatos_recorte(r["object"], r["segment"])
        if not cs:
            continue
        bn = max(cs, key=lambda c: c["cap_n"])
        bi = max(cs, key=lambda c: c["cap_i"])
        cn.append(dict(bn, tipo="n"))
        solapa = abs(bn["y0"] - bi["y0"]) < CROP // 2 and abs(bn["x0"] - bi["x0"]) < CROP // 2
        if not solapa:
            ci_.append(dict(bi, tipo="i"))
    def rr(lst, key):
        lst = sorted(lst, key=lambda c: -c[key])
        po = {}
        for c in lst:
            po.setdefault(c["obj"], []).append(c)
        out_ = []
        while any(po.values()):
            for o_ in sorted(po):
                if po[o_]:
                    out_.append(po[o_].pop(0))
        return out_
    ln, li = rr(cn, "cap_n"), rr(ci_, "cap_i")
    elegidos = []
    while (ln or li) and len(elegidos) < a.n_recortes:
        for lst in (ln, ln, li):            # 2 de cada 3 recortes orientados a sitios sin tinta
            if lst and len(elegidos) < a.n_recortes:
                elegidos.append(lst.pop(0))
    objs = sorted({c["obj"] for c in elegidos})
    usados = {(c["obj"], c["seg"]) for c in elegidos}
    log(f"recortes elegidos: {len(elegidos)} " + json.dumps({o: sum(c['obj'] == o for c in elegidos) for o in objs}))
    # 2. bancos: 1203 A; propios por rollo (de segmentos NO elegidos como receptores, o de otra ventana)
    b1203 = banco_1203A(rng)
    log(f"banco 1203 A: {len(b1203.items)} plantillas")
    bown = {}
    for o in objs:
        items = []
        libres = [r for r in rows if r["object"] == o and (o, r["segment"]) not in usados]
        fuentes = libres[:2] if libres else [r for r in rows if r["object"] == o][:2]
        for r in fuentes:
            Z, H, W = map(int, r["canvas_zyx"].split("x"))
            ys = slice(max(0, H // 2 - 1536), min(H, H // 2 + 1536))
            xs = slice(max(0, W // 2 - 1536), min(W, W // 2 + 1536))
            if (o, r["segment"]) in usados:            # otra ventana del mismo segmento: la mitad opuesta
                c = next(c for c in elegidos if (c["obj"], c["seg"]) == (o, r["segment"]))
                ys = slice(0, c["y0"]) if c["y0"] > H - c["y0"] - c["h"] else slice(c["y0"] + c["h"], H)
            items += banco_propio(o, r["segment"], ys, xs, np.random.default_rng(zlib.crc32(r["segment"].encode())))
        bown[o] = Banco(items, rng)
        log(f"banco propio {o}: {len(items)} plantillas de {[r['segment'] for r in fuentes]}")
    # 3. cupos globales -> por recorte (proporcional a la capacidad), luego por sitio
    objetivo = {(c, s): int(round(n * a.escala)) for c, d in ORIGEN.items() for s, n in d.items()}
    pend = []
    for (c, s), n in objetivo.items():
        pend += [(c, s)] * n
    rng.shuffle(pend)
    pend_noink = [p for p in pend if p[0].endswith("noink")]
    pend_ink = [p for p in pend if p[0].endswith("_ink")]
    manif = dict(version="r44-hn-0.1", seed=a.seed, objetivo={f"{c}/{s}": n for (c, s), n in objetivo.items()},
                 recortes=[], hechos={})
    datasets = {"segments": [], "surface_volume_paths": {}, "phys": {}, "rep": {}}
    hechos = {}
    t_ini = time.time()
    for ic, c in enumerate(elegidos):
        if not pend_noink and not pend_ink:
            break
        o, seg = c["obj"], c["seg"]
        ys, xs = slice(c["y0"], c["y0"] + c["h"]), slice(c["x0"], c["x0"] + c["w"])
        S = leer_sv(o, seg, ys, xs)
        ink = leer_lab(o, seg, "inklabels", ys, xs)
        sup = leer_lab(o, seg, "supervision_mask", ys, xs)
        valid = S.max(0) > 0
        L, H, W = S.shape
        U = C.picos(S, valid)
        fR, _, ci = C.caras(S, np.arange(L) - (L - 1) / 2.0, valid)
        jR = np.clip(np.rint(fR + (L - 1) / 2.0), 0, L - 1).astype(np.int64)
        okb = np.isfinite(ci["fR"]).astype(np.float32)
        okface = np.zeros((H, W), np.float32)
        upb = np.kron(okb, np.ones((16, 16), np.float32))
        okface[:upb.shape[0], :upb.shape[1]] = upb[:H, :W]
        qR = C.cuantiles(S, valid)
        v4 = S[:, ::4, ::4][:, valid[::4, ::4]]
        aq = np.percentile(v4[(v4 > 0) & (v4 < U["T40"] - 0.15 * (U["papiro"] - U["aire"]))], np.linspace(0, 100, 201))
        pq = np.percentile(v4[v4 >= U["T55"]], np.linspace(0, 100, 201))
        sts = sitios(ink, sup, valid, okface, np.random.default_rng(zlib.crc32(f"{a.seed}:{seg}".encode())))
        resto = len(elegidos) - ic
        n_n = int(np.ceil(1.3 * len(pend_noink) / resto))
        n_i = int(np.ceil(1.3 * len(pend_ink) / resto))
        X = S.astype(np.float32)
        regs = []
        foot = np.zeros((H, W), bool)
        cnt = {"noink": 0, "ink": 0}
        for (cy, cx, t) in sts:
            lista = pend_noink if t == "noink" else pend_ink
            if not lista or cnt[t] >= (n_n if t == "noink" else n_i):
                continue
            cel, src = lista.pop()
            cnt[t] += 1
            rs = np.random.default_rng(zlib.crc32(f"{a.seed}:{seg}:{cy}:{cx}".encode()))
            sigma = float(rs.uniform(0.5, 2.0))
            t2 = bool(rs.random() < 0.30)
            kr, fl = int(rs.integers(4)), bool(rs.integers(2))
            gap = cel.startswith("gap")
            info = dict(cy=cy + c["y0"], cx=cx + c["x0"], cell=cel, src=src, sigma=round(sigma, 3), t2=t2, rot=kr,
                        flip=fl)
            if src in ("a1203", "own"):
                bank = b1203 if src == "a1203" else bown[o]
                try:
                    ti, it = bank.tomar()
                except RuntimeError:
                    bank = bown[o] if src == "a1203" else b1203
                    ti, it = bank.tomar()
                    info["src_fallback"] = True
                M, V = orientar([it["M"], it["V"]], kr, fl)
                if gap:
                    vals = mapear(V, it["q"], qR)
                elif it["Vc"] is not None:
                    vals = mapear(orientar([it["Vc"]], kr, fl)[0], it["q"], qR)
                else:
                    vals = np.stack([campo_cuantiles(rs, (Q, Q), pq) for _ in range(K)])
                    info["placebo_campo"] = True
                kks = list(range(1, K + 1))
                info["tpl"] = it["id"]
            else:
                par = dict(thickness=int(rs.integers(1, 9)), distance=int(rs.integers(1, 9)),
                           coverage=float(rs.uniform(0.1, 0.9)), grain=float(rs.choice([2, 4, 8, 16])),
                           extent=int(rs.choice([32, 64, Q])))
                yy, xx = np.mgrid[:Q, :Q] - (Q - 1) / 2.0
                reg = (yy ** 2 + xx ** 2) <= (par["extent"] / 2.0) ** 2 if par["extent"] < Q else np.ones((Q, Q), bool)
                f = ndi.gaussian_filter(rs.standard_normal((Q, Q)).astype(np.float32), par["grain"])
                m2 = (f >= np.quantile(f[reg], 1 - par["coverage"])) & reg
                M = np.repeat(m2[None], par["thickness"], 0)
                qq = aq if gap else pq
                vals = np.stack([campo_cuantiles(rs, (Q, Q), qq) for _ in range(par["thickness"])])
                kks = list(range(par["distance"], par["distance"] + par["thickness"]))
                info["synth"] = par
            if t2:
                D3 = ndi.binary_dilation(M.any(0), iterations=3)
                M = np.repeat(D3[None], len(kks), 0)
                if vals.shape[0] != len(kks):
                    vals = vals[:len(kks)]
            aplicar(X, jR, cy, cx, M, vals, kks, sigma)
            sq = (slice(cy - Q // 2, cy + Q // 2), slice(cx - Q // 2, cx + Q // 2))
            foot[sq] |= M.any(0)
            regs.append(info)
            hechos[(cel, src)] = hechos.get((cel, src), 0) + 1
        if not regs:
            continue
        sid = f"hn{ic:02d}{c['tipo']}_{o}_{seg[:14]}"
        d = out / "segs" / sid
        d.mkdir(parents=True, exist_ok=True)
        cen = np.zeros((H, W), bool)
        for r_ in regs:
            cen[r_["cy"] - c["y0"], r_["cx"] - c["x0"]] = True
        vecindad = ndi.binary_dilation(cen, iterations=Q // 2 + 48)   # cuadrado de 96 + 48 px por lado
        sup_out = sup & vecindad & valid
        Xu = np.clip(np.rint(X), 0, 255).astype(np.uint8)
        escribir_zarr(d / "sv.zarr", Xu, CODEC, (L, 128, 128))
        lab = np.zeros((L, H, W), np.uint8)
        lab[L // 2] = ink.astype(np.uint8) * 255
        escribir_zarr(d / f"{sid}_inklabels.zarr", lab, LAB_CODEC, (L, 128, 128))
        lab[L // 2] = sup_out.astype(np.uint8) * 255
        escribir_zarr(d / f"{sid}_supervision_mask.zarr", lab, LAB_CODEC, (L, 128, 128))
        np.save(d / "huella.npy", np.packbits(foot))
        (d / "sitios.json").write_text(json.dumps(dict(obj=o, seg=seg, y0=c["y0"], x0=c["x0"], shape=[L, H, W],
                                                       umbrales=U, sitios=regs), indent=1,
                                                  default=lambda v: v.item() if hasattr(v, "item") else str(v)))
        datasets["segments"].append(sid)
        datasets["surface_volume_paths"][sid] = str(d / "sv.zarr")
        manif["recortes"].append(dict(id=sid, obj=o, seg=seg, y0=c["y0"], x0=c["x0"], h=H, w=W, n_sitios=len(regs),
                                      sup_px=int(sup_out.sum()), cambio_medio=float(np.abs(Xu.astype(np.int16) - S).mean())))
        log(f"{sid}: {len(regs)} sitios ({cnt}), quedan {len(pend_noink)}+{len(pend_ink)}; {time.time() - t_ini:.0f}s")
    manif["hechos"] = {f"{c}/{s}": n for (c, s), n in sorted(hechos.items())}
    manif["faltan"] = dict(noink=len(pend_noink), ink=len(pend_ink))
    manif["usos_1203A"] = dict(n_plantillas=len(b1203.items), max=int(b1203.usos.max()) if len(b1203.items) else 0,
                               usadas=int((b1203.usos > 0).sum()))
    manif["usos_propios"] = {o: dict(n=len(b.items), max=int(b.usos.max()) if len(b.items) else 0) for o, b in bown.items()}
    (out / "manifest.json").write_text(json.dumps(manif, indent=1))
    ds = [{
        "segments_path": str(out / "segs"),
        "segments": datasets["segments"],
        "surface_volume_paths": datasets["surface_volume_paths"],
        "volume_scale": 0,
        "source_family": "r44_hn",
        "sampling_scroll": "HN",
        "sampling_physical_segment_keys": {s: f"HN:{s}" for s in datasets["segments"]},
        "sampling_representation_keys": {s: f"r44_hn:{s}" for s in datasets["segments"]},
    }]
    (out / "dataset.json").write_text(json.dumps({"datasets": ds}, indent=1))
    h = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
    log(f"FIN: {len(datasets['segments'])} segmentos HN; hechos {manif['hechos']}; faltan {manif['faltan']}; "
        f"manifest sha256 {h}")


if __name__ == "__main__":
    main()
