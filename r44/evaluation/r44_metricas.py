"""r44: E1-E6 en validacion (PREREG secciones 4 y 5) a partir de histogramas de 256 niveles.

Base = argus-v3 con los VALORES DE FASE 0: los histogramas de la base se calculan de los mapas que guardo la fase 0
(fase0/iny/0009B_125754_val.npz, completo/0009B_125754.npz, w053/w053.npz, json/1203_val.json), con tau = 128.
Aritmetica = fase0/scripts/f0_val.py (met_hist, contrastes por sitio, bootstrap de sitios 10,000 y de 116 bloques
de 192 px 2,000, RNG default_rng(42) en el mismo orden: primero bloques, luego sitios), cambiando 128 por tau_m.
"""
import csv
import json
import re

import numpy as np

import r44_ev_comun as F
import r44_iny as I

NB = 10_000
NB_BLOQ = 2000
CLAVE = "0009B_125754"
V_VAL = ("C_w026", "C_w031")
V_CONTAM = ("A_w031", "A_w032", "A_w038")
CONTR = {"hF-pF": ("hF@FF", "pF@FF"), "hZ-pZ": ("hZ@FZ", "pZ@FZ"), "hown-pown": ("hown@Fown", "pown@Fown"),
         "hT2-pT2": ("hT2@FF", "pT2@FF"), "pF-base": ("pF@FF", "base@FF"), "hF-base": ("hF@FF", "base@FF"),
         "perm(hF-base)": ("hF_perm@FF", "base_perm@FF"), "anillo(hF-pF)": ("hF@anF", "pF@anF")}
OBJ_TAU = 0.875


# ------------------------------------------------------------------ insumos
def _etq():
    E = np.load(F.R40V / "res" / CLAVE / "mapas_base.npz")
    return E["valid"], E["ink"], E["sup"]


def base_fase0(lector="argus-v3"):
    """histogramas del lector de referencia desde los mapas de fase 0 (cacheados en eval/ref/)."""
    p = F.EVAL / "ref" / f"fase0_{lector}.npz"
    if not p.exists():
        import r44_eval as E
        keys = I.claves_hist(I.TODAS)
        Z = np.load(F.F0 / "iny" / "0009B_125754_val.npz")
        cov = json.loads(str(Z["cov"]))
        n = len(cov)
        H = np.zeros((n, len(keys), 256), np.int32)
        for s in range(n):
            for ki, (cc, cond, reg) in enumerate(keys):
                R = Z[f"s{s}_{cc[0]}_reg_{reg}"]
                H[s, ki] = F.hist(Z[f"s{s}_{cc}_{cond}_{lector}"][R])
        valid, ink, sup = _etq()
        R0 = np.load(F.F0 / "completo" / "0009B_125754.npz")
        reg = {}
        for cfg in ("a", "b", "c", "a_perm"):
            for k, v in E.hists_region(R0[f"{lector}_{cfg}"], valid, ink, sup, bloques=(cfg == "a")).items():
                reg[f"reg_{cfg}_{k}"] = v
        W = np.load(F.F0 / "w053" / "w053.npz")
        w = {f"w053_v{i}_hv": F.hist(W[f"v{i}_{lector}"][W[f"v{i}_valid"]]) for i in range(3)}
        J = json.loads((F.F0 / "json" / "1203_val.json").read_text())
        nom = {"argus-v3": "argus", "reader-v3": "reader"}[lector]
        v12 = {f"v1203_{v}_{cfg}_hz": np.array(J[v][cfg][nom]["hist"], np.int64) for v in J for cfg in ("fuerte", "eje")}
        F.savez(p, sit_H=H, sit_claves=json.dumps([f"{cc}|{c}|{r}" for cc, c, r in keys]), cov=json.dumps(cov),
                **reg, **w, **v12)
    return _desempacar(np.load(p), "fase0")


def _desempacar(Z, fuente):
    out = dict(fuente=fuente, sit=None, region={}, w053=None, v1203={})
    if "sit_H" in Z.files:
        out["sit"] = dict(H=Z["sit_H"], claves=json.loads(str(Z["sit_claves"])), cov=json.loads(str(Z["cov"])))
    for k in Z.files:
        m = re.match(r"reg_(a_perm|a|b|c)_(hp|hn|hv|hz|hpb|hnb)$", k)
        if m:
            out["region"].setdefault(m[1], {})[m[2]] = Z[k]
        m = re.match(r"v1203_(\w_w\d+)_(fuerte|eje)_hz$", k)
        if m:
            out["v1203"][(m[1], m[2])] = Z[k]
    w = [Z[f"w053_v{i}_hv"] for i in range(3) if f"w053_v{i}_hv" in Z.files]
    out["w053"] = w or None
    return out


def cargar_modelo(nombre):
    """histogramas de un modelo: completa (si existe) y ligera; se comprueba que coincidan donde se solapan."""
    out = dict(fuente=[], sit=None, region={}, w053=None, v1203={}, avisos=[])
    lig = F.EVAL / "ligera" / f"{nombre}.npz"
    D = F.EVAL / "completa" / nombre
    if lig.exists():
        Z = np.load(lig)
        out["fuente"].append("ligera")
        out["sit"] = dict(H=Z["sit_H"], claves=json.loads(str(Z["sit_claves"])), cov=json.loads(str(Z["cov"])))
        for k in Z.files:
            m = re.match(r"reg_(a)_(hp|hn|hv|hz|hpb|hnb)$", k)
            if m:
                out["region"].setdefault("a", {})[m[2]] = Z[k]
    if (D / "iny.npz").exists():
        Z = np.load(D / "iny.npz")
        out["fuente"].append("completa/iny")
        s = dict(H=Z["sit_H"], claves=json.loads(str(Z["sit_claves"])), cov=json.loads(str(Z["cov"])))
        if out["sit"] is not None:
            for ki, k in enumerate(out["sit"]["claves"]):
                if k in s["claves"] and not np.array_equal(out["sit"]["H"][:, ki], s["H"][:, s["claves"].index(k)]):
                    out["avisos"].append(f"ligera y completa difieren en {k}")
        out["sit"] = s
    if (D / "region.npz").exists():
        Z = np.load(D / "region.npz")
        out["fuente"].append("completa/region")
        prev = out["region"].get("a")
        out["region"] = {}
        for k in Z.files:
            m = re.match(r"(a_perm|a|b|c)_(hp|hn|hv|hz|hpb|hnb)$", k)
            if m:
                out["region"].setdefault(m[1], {})[m[2]] = Z[k]
        if prev is not None and not np.array_equal(prev["hv"], out["region"]["a"]["hv"]):
            out["avisos"].append("ligera y completa difieren en la region (a)")
    if (D / "w053.npz").exists():
        Z = np.load(D / "w053.npz")
        out["fuente"].append("completa/w053")
        out["w053"] = [Z[f"v{i}_hv"] for i in range(3)]
    if (D / "1203.npz").exists():
        Z = np.load(D / "1203.npz")
        out["fuente"].append("completa/1203")
        for v in json.loads(str(Z["vueltas"])):
            for cfg in ("fuerte", "eje"):
                out["v1203"][(v, cfg)] = Z[f"{v}_{cfg}_hz"]
    assert out["sit"] is not None or out["region"], f"sin lecturas para {nombre}"
    return out


# ------------------------------------------------------------------ aritmetica (= f0_val)
def por_sitio(sit, tau):
    """f[cc]["cond@reg"] = fraccion >= tau por sitio."""
    f = {}
    for ki, k in enumerate(sit["claves"]):
        cc, cond, reg = k.split("|")
        f.setdefault(cc, {})[f"{cond}@{reg}"] = F.f_ge(sit["H"][:, ki], tau)
    return f


def contrastes(f, fb, clase, idx):
    out = {}
    for cc in f:
        o = {}
        for nom, (x, y) in CONTR.items():
            if x not in f[cc] or y not in f[cc]:
                continue
            d = f[cc][x] - f[cc][y]
            ok = np.isfinite(d)
            dd = np.where(ok, d, 0.0)
            bm = (dd[idx] * ok[idx]).sum(1) / np.maximum(ok[idx].sum(1), 1)
            da = fb[cc][x] - fb[cc][y]
            oka = np.isfinite(da)
            dda = np.where(oka, da, 0.0)
            bma = (dda[idx] * oka[idx]).sum(1) / np.maximum(oka[idx].sum(1), 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                red = 1 - bm / np.where(np.abs(bma) > 1e-9, bma, np.nan)
            mS = float(np.nanmean(d[clase == "S"])) if (clase == "S").any() else None
            o[nom] = dict(media=float(np.nanmean(d)), ic=F.ic(bm), n=int(ok.sum()), media_S=mS,
                          base=float(np.nanmean(da)),
                          reduccion=float(1 - np.nanmean(d) / np.nanmean(da)) if abs(np.nanmean(da)) > 1e-9 else None,
                          ic_reduccion=F.ic(red[np.isfinite(red)]) if np.isfinite(red).any() else None,
                          ic_diferencia_con_base=F.ic(bma - bm))
        if "tinta@Ftinta" in f[cc]:
            t, ta = f[cc]["tinta@Ftinta"], fb[cc]["tinta@Ftinta"]
            bt, bta = np.nanmean(t[idx], 1), np.nanmean(ta[idx], 1)
            o["tinta_trasplantada"] = dict(f=float(np.nanmean(t)), ic=F.ic(bt), base=float(np.nanmean(ta)),
                                           razon_base=float(np.nanmean(t) / np.nanmean(ta)), ic_razon=F.ic(bt / bta),
                                           ptinta=float(np.nanmean(f[cc]["ptinta@Ftinta"])),
                                           sin_inyectar=float(np.nanmean(f[cc]["base@Ftinta"])))
        for c in ("base", "hF", "pF"):
            if f"{c}@FF" in f[cc]:
                o[f"{c}_f"] = float(np.nanmean(f[cc][f"{c}@FF"]))
        out[cc] = o
    return out


def region_met(R, tau, idx_blk, Rb=None, idx_ok=True):
    out = {}
    if "a" in R:
        a = R["a"]
        mh = F.met_hist(a["hp"], a["hn"])
        out.update(mh)
        out["f_tau_tinta"] = float(F.f_ge(a["hp"], tau))
        out["f_tau_sintinta"] = float(F.f_ge(a["hn"], tau))
        out["f_tau_region"] = float(F.f_ge(a["hv"], tau))
        out["f128_region"] = float(F.f_ge(a["hv"], 128))
        if "hpb" in a:
            vals = []
            for row in idx_blk:
                hp, hn = a["hpb"][row].sum(0), a["hnb"][row].sum(0)
                m = F.met_hist(hp, hn)
                vals.append((m["auc"], m["ap"], m["m2"], float(F.f_ge(hp, tau))))
            out["_boot"] = np.array(vals)
    if "b" in R:
        out["auc_invertido"] = F.met_hist(R["b"]["hp"], R["b"]["hn"])["auc"]
    if "a_perm" in R:
        p = R["a_perm"]
        out["f_tau_perm_region"] = float(F.f_ge(p["hv"], tau))
        out["f_tau_perm_sup"] = float(F.f_ge(p["hz"], tau))
        out["f128_perm_region"] = float(F.f_ge(p["hv"], 128))
        out["auc_perm"] = F.met_hist(p["hp"], p["hn"])["auc"]
    if "c" in R:
        out["auc_c"] = F.met_hist(R["c"]["hp"], R["c"]["hn"])["auc"]
        out["f_tau_c_region"] = float(F.f_ge(R["c"]["hv"], tau))
    return out


def m8_de(w, t):
    if not w:
        return None
    num = sum(int(h[t:].sum()) for h in w)
    den = sum(int(h.sum()) for h in w)
    return num / den


def evaluar(Mo, B, tau, tau_b=128):
    """todas las cifras de un modelo (Mo) frente a la base (B) a los umbrales tau (modelo) y tau_b (base)."""
    rng = np.random.default_rng(42)
    nb = len(B["region"]["a"]["hpb"])
    idx_blk = rng.integers(0, nb, size=(NB_BLOQ, nb))
    nsit = B["sit"]["H"].shape[0]
    idx_sit = rng.integers(0, nsit, size=(NB, nsit))
    rb = region_met(B["region"], tau_b, idx_blk)
    rm = region_met(Mo["region"], tau, idx_blk)
    if "_boot" in rm:
        bb, ba = rm.pop("_boot"), rb["_boot"]
        rm["ic_bloques"] = dict(auc=F.ic(bb[:, 0]), ap=F.ic(bb[:, 1]), m2=F.ic(bb[:, 2]), f_tau_tinta=F.ic(bb[:, 3]),
                                d_auc=F.ic(bb[:, 0] - ba[:, 0]), d_ap=F.ic(bb[:, 1] - ba[:, 1]),
                                d_m2=F.ic(bb[:, 2] - ba[:, 2]), n_bloques=int(nb))
    rb.pop("_boot", None)
    sit = None
    if Mo["sit"] is not None:
        # la base tiene todas las claves; el modelo, las suyas (ligera: base/hF/pF)
        clase = np.array([d["clase"] for d in Mo["sit"]["cov"]])
        assert len(clase) == nsit, (len(clase), nsit)
        f = por_sitio(Mo["sit"], tau)
        fb = por_sitio(B["sit"], tau_b)
        sit = contrastes(f, fb, clase, idx_sit)
    t80 = rm.get("t80")
    m8 = m8_de(Mo["w053"], t80) if t80 is not None else None
    m8_b = m8_de(B["w053"], rb["t80"])
    v12 = {}
    for (v, cfg), h in Mo["v1203"].items():
        hb = B["v1203"].get((v, cfg))
        v12.setdefault(v, {})[cfg] = dict(f=float(F.f_ge(h, tau)), base=None if hb is None else float(F.f_ge(hb, tau_b)),
                                          px=int(h.sum()))
    return dict(tau=int(tau), region=rm, region_base=rb, sitios=sit, m8=m8, m8_base=m8_b, t80_base=rb["t80"],
                v1203=v12)


# ------------------------------------------------------------------ criterios (PREREG 5)
def criterios(e):
    rm, rb, sit = e["region"], e["region_base"], e["sitios"]
    C = {}
    # E1
    if sit is not None:
        e1 = {}
        for cc in ("Ra", "Vc"):
            d = sit[cc]["hF-pF"]
            e1[cc] = dict(media=d["media"], ic=d["ic"], base=d["base"], reduccion=d["reduccion"],
                          ic_reduccion=d["ic_reduccion"],
                          pasa=bool(d["media"] <= 0.05 and d["reduccion"] is not None and d["reduccion"] >= 0.60
                                    and d["ic_reduccion"] is not None and d["ic_reduccion"][0] > 0))
        C["E1"] = dict(por_cfg=e1, pasa=all(x["pasa"] for x in e1.values()))
    # E2
    if "auc" in rm:
        C["E2"] = dict(auc=rm["auc"], auc_base=rb["auc"], d_auc=rm["auc"] - rb["auc"], ap=rm["ap"], ap_base=rb["ap"],
                       d_ap=rm["ap"] - rb["ap"], f_tau_tinta=rm["f_tau_tinta"], ic=rm.get("ic_bloques"),
                       pasa_auc=bool(rm["auc"] >= rb["auc"] - 0.010), pasa_ap=bool(rm["ap"] >= rb["ap"] - 0.020))
        C["E2"]["pasa"] = C["E2"]["pasa_auc"] and C["E2"]["pasa_ap"]
    # E3
    if "m2" in rm:
        e3 = dict(t80=rm["t80"], m2=rm["m2"], m2_base=rb["m2"], pasa_m2=bool(rm["m2"] <= rb["m2"]),
                  m8=e["m8"], m8_base=e["m8_base"], pasa_m8=None if e["m8"] is None else bool(e["m8"] <= e["m8_base"]))
        e3["pasa"] = None if e3["pasa_m8"] is None else bool(e3["pasa_m2"] and e3["pasa_m8"])
        C["E3"] = e3
    # E4 (C w026, C w031)
    if all(v in e["v1203"] for v in V_VAL):
        filas = {}
        for v in V_VAL:
            d = e["v1203"][v]
            filas[v] = dict(fuerte=d["fuerte"]["f"], eje=d["eje"]["f"], eje_base=d["eje"]["base"],
                            fuerte_base=d["fuerte"]["base"],
                            pasa=bool(d["fuerte"]["f"] <= 0.08 and d["eje"]["f"] <= d["eje"]["base"] + 0.01))
        C["E4"] = dict(vueltas=filas, pasa=all(x["pasa"] for x in filas.values()))
    cont = {v: e["v1203"][v] for v in V_CONTAM if v in e["v1203"]}
    if cont:
        C["E4_contaminadas_A"] = dict(nota="banda A = donante de entrenamiento: solo informativo",
                                      vueltas={v: dict(fuerte=d["fuerte"]["f"], eje=d["eje"]["f"],
                                                       fuerte_base=d["fuerte"]["base"], eje_base=d["eje"]["base"])
                                               for v, d in cont.items()})
    # E5
    e5 = {}
    if "auc_invertido" in rm:
        e5.update(auc_invertido=rm["auc_invertido"], auc_invertido_base=rb["auc_invertido"],
                  pasa_inv=bool(rm["auc_invertido"] <= rb["auc_invertido"] + 0.01))
    if "f_tau_perm_region" in rm:
        e5.update(f_tau_perm=rm["f_tau_perm_region"], f_tau_perm_sup=rm["f_tau_perm_sup"],
                  pasa_perm=bool(rm["f_tau_perm_region"] <= 0.01))
    if sit is not None:
        pl = {}
        for cc in ("Ra", "Vc"):
            pb = sit[cc]["pF-base"]
            pl[cc] = dict(placebo_menos_base=pb["media"], ic=pb["ic"], base=pb["base"],
                          pasa=bool(pb["media"] <= pb["base"] + 0.02))
        e5.update(placebo=pl, pasa_placebo=all(x["pasa"] for x in pl.values()))
        tt = sit["Ra"].get("tinta_trasplantada")
        if tt is not None:
            e5.update(tinta=tt, pasa_tinta=bool(tt["f"] >= 0.30 and tt["f"] >= 0.80 * tt["base"]))
    req = ("pasa_inv", "pasa_perm", "pasa_placebo", "pasa_tinta")
    e5["pasa"] = all(e5[k] for k in req) if all(k in e5 for k in req) else None
    C["E5"] = e5
    # E6 (informativo)
    if sit is not None:
        e6 = {}
        for cc in ("Ra", "Vc"):
            for nom in ("hown-pown", "hT2-pT2", "hZ-pZ"):
                if nom in sit[cc]:
                    d = sit[cc][nom]
                    e6[f"{cc}:{nom}"] = dict(media=d["media"], ic=d["ic"], base=d["base"], reduccion=d["reduccion"],
                                             ic_reduccion=d["ic_reduccion"])
        C["E6"] = e6
    ks = ("E1", "E2", "E3", "E4", "E5")
    vals = [C.get(k, {}).get("pasa") for k in ks]
    C["pasa_E1_E5"] = None if any(v is None for v in vals) else bool(all(vals))
    C["evaluables"] = [k for k, v in zip(ks, vals) if v is not None]
    return C


def nombre_partes(n):
    m = re.match(r"(.+)-p(\d+)$", n)
    return (m[1], int(m[2])) if m else (n, None)


def calcular(nombre):
    B = base_fase0("argus-v3")
    Mo = cargar_modelo(nombre)
    assert "a" in Mo["region"], "falta la region (a): corre 'ligera' o 'completa'"
    tau = F.tau_m(Mo["region"]["a"]["hp"], OBJ_TAU)
    e = evaluar(Mo, B, tau)
    e128 = evaluar(Mo, B, 128)
    corr, paso = nombre_partes(nombre)
    exp = F.ruta_ckpt(nombre).with_suffix(".json")
    meta = json.loads(exp.read_text()) if exp.exists() else {}
    r = dict(nombre=nombre, corrida=corr, paso=paso, fuentes=Mo["fuente"], avisos=Mo["avisos"],
             evaluacion="completa" if "completa/iny" in Mo["fuente"] else "ligera",
             tau_m=int(tau), tau_objetivo=OBJ_TAU,
             recobrado_en_tau=float(F.f_ge(Mo["region"]["a"]["hp"], tau)),
             recobrado_en_tau_mas_1=float(F.f_ge(Mo["region"]["a"]["hp"], tau + 1)),
             sha256_pesos=meta.get("sha256_pesos"), sha256_archivo=meta.get("sha256_archivo"),
             pesos=meta.get("pesos"), step_ckpt=meta.get("step"),
             criterios=criterios(e), cifras=e,
             f128_crudo=dict(criterios=criterios(e128), cifras=e128))
    return r


def imprimir(r):
    c = r["criterios"]

    def s(k):
        v = c.get(k, {}).get("pasa")
        return "-" if v is None else ("S" if v else "n")
    e1 = c.get("E1", {}).get("por_cfg", {})
    e2 = c.get("E2", {})
    e3 = c.get("E3", {})
    print(f"{r['nombre']:24s} tau {r['tau_m']:3d} | E1 {s('E1')} (a {e1.get('Ra', {}).get('media', float('nan')):+.3f} "
          f"R {e1.get('Ra', {}).get('reduccion') or float('nan'):+.2f}; c {e1.get('Vc', {}).get('media', float('nan')):+.3f} "
          f"R {e1.get('Vc', {}).get('reduccion') or float('nan'):+.2f}) | E2 {s('E2')} (AUC {e2.get('auc', float('nan')):.4f} "
          f"AP {e2.get('ap', float('nan')):.4f}) | E3 {s('E3')} (M2 {e3.get('m2', float('nan')):.4f} M8 {e3.get('m8')}) "
          f"| E4 {s('E4')} | E5 {s('E5')} => {c['pasa_E1_E5']}  [{r['evaluacion']}]", flush=True)


COLS = ["nombre", "corrida", "paso", "evaluacion", "tau_m", "auc", "d_auc", "ap", "d_ap", "t80", "m2", "m8",
        "E1a_media", "E1a_R", "E1a_R_ic_lo", "E1c_media", "E1c_R", "E1c_R_ic_lo",
        "E1_pasa", "E2_pasa", "E3_pasa", "E4_pasa", "E5_pasa", "pasa_E1_E5",
        "E4_w026_fuerte", "E4_w031_fuerte", "E4_w026_eje", "E4_w031_eje",
        "auc_inv", "perm_f", "placebo_a", "placebo_c", "tinta_f",
        "E6_own_a", "E6_own_c", "E6_T2_a", "E6_T2_c",
        "f128_tinta", "f128_E1a", "f128_E1c", "f128_placebo_a", "f128_placebo_c", "f128_E4_w026_fuerte",
        "f128_E4_w031_fuerte", "f128_perm", "f128_tinta_trasp",
        "curva_dhueco_a", "curva_dhueco_c", "curva_auc", "curva_m2", "sha256_pesos"]


def fila(r):
    c, k = r["criterios"], r["f128_crudo"]["criterios"]
    e1, k1 = c.get("E1", {}).get("por_cfg", {}), k.get("E1", {}).get("por_cfg", {})
    g = lambda d, *ks: _g(d, ks)  # noqa: E731
    e4 = c.get("E4", {}).get("vueltas", {})
    e5, k5 = c.get("E5", {}), k.get("E5", {})
    e6 = c.get("E6", {})
    out = dict(nombre=r["nombre"], corrida=r["corrida"], paso=r["paso"], evaluacion=r["evaluacion"], tau_m=r["tau_m"],
               auc=g(c, "E2", "auc"), d_auc=g(c, "E2", "d_auc"), ap=g(c, "E2", "ap"), d_ap=g(c, "E2", "d_ap"),
               t80=g(c, "E3", "t80"), m2=g(c, "E3", "m2"), m8=g(c, "E3", "m8"),
               E1a_media=g(e1, "Ra", "media"), E1a_R=g(e1, "Ra", "reduccion"),
               E1a_R_ic_lo=(g(e1, "Ra", "ic_reduccion") or [None])[0],
               E1c_media=g(e1, "Vc", "media"), E1c_R=g(e1, "Vc", "reduccion"),
               E1c_R_ic_lo=(g(e1, "Vc", "ic_reduccion") or [None])[0],
               E1_pasa=g(c, "E1", "pasa"), E2_pasa=g(c, "E2", "pasa"), E3_pasa=g(c, "E3", "pasa"),
               E4_pasa=g(c, "E4", "pasa"), E5_pasa=g(c, "E5", "pasa"), pasa_E1_E5=c.get("pasa_E1_E5"),
               E4_w026_fuerte=g(e4, "C_w026", "fuerte"), E4_w031_fuerte=g(e4, "C_w031", "fuerte"),
               E4_w026_eje=g(e4, "C_w026", "eje"), E4_w031_eje=g(e4, "C_w031", "eje"),
               auc_inv=e5.get("auc_invertido"), perm_f=e5.get("f_tau_perm"),
               placebo_a=g(e5, "placebo", "Ra", "placebo_menos_base"), placebo_c=g(e5, "placebo", "Vc", "placebo_menos_base"),
               tinta_f=g(e5, "tinta", "f"),
               E6_own_a=g(e6, "Ra:hown-pown", "media"), E6_own_c=g(e6, "Vc:hown-pown", "media"),
               E6_T2_a=g(e6, "Ra:hT2-pT2", "media"), E6_T2_c=g(e6, "Vc:hT2-pT2", "media"),
               f128_tinta=g(r, "cifras", "region", "f128_tinta"),
               f128_E1a=g(k1, "Ra", "media"), f128_E1c=g(k1, "Vc", "media"),
               f128_placebo_a=g(k5, "placebo", "Ra", "placebo_menos_base"),
               f128_placebo_c=g(k5, "placebo", "Vc", "placebo_menos_base"),
               f128_E4_w026_fuerte=g(k, "E4", "vueltas", "C_w026", "fuerte"),
               f128_E4_w031_fuerte=g(k, "E4", "vueltas", "C_w031", "fuerte"),
               f128_perm=k5.get("f_tau_perm"), f128_tinta_trasp=g(k5, "tinta", "f"),
               curva_dhueco_a=g(e1, "Ra", "media"), curva_dhueco_c=g(e1, "Vc", "media"),
               curva_auc=g(c, "E2", "auc"), curva_m2=g(c, "E3", "m2"), sha256_pesos=r.get("sha256_pesos"))
    return {kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in out.items()}


def _g(d, ks):
    for kk in ks:
        if not isinstance(d, dict) or kk not in d:
            return None
        d = d[kk]
    return d


def escribir_csv():
    filas = []
    for p in sorted(F.EVAL.glob("val_*.json")):
        try:
            filas.append(fila(json.loads(p.read_text())))
        except Exception as e:  # noqa: BLE001
            F.log(f"AVISO: no se pudo tabular {p.name}: {e}")
    filas.sort(key=lambda x: (str(x["corrida"]), x["paso"] if x["paso"] is not None else -1))
    F.TABLAS.mkdir(parents=True, exist_ok=True)
    tmp = F.TABLAS / "validacion.csv.tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for x in filas:
            w.writerow(x)
    tmp.replace(F.TABLAS / "validacion.csv")
