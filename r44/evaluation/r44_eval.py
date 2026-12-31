#!/usr/bin/env python
"""r44: cadena de evaluacion en validacion de los checkpoints del afinado (Mac A, Core ML).

Subcomandos (todos con .venv-coreml/bin/python -W ignore):
  exportar <ckpt_entrenador.pth> <nombre> [--pesos ema|model]   checkpoint delgado {model, config, step} + sha256
  convertir <nombre>        Core ML stem2d/todo/b1/fp16 (r32.cmd_convertir) -> eval/pkg/
  paridad <nombre>          Core ML vs torch CPU fp32 en un recorte de 0009B (>= 99.9 % a <= 1 nivel)
  ligera <nombre>           E1 (base/hF/pF en (a) y (c), 38 sitios, banda C) + region (a) (AUC, AP, tau_m, M2)
  completa <nombre>         seccion 5 de PREREG: todas las ventanas de f0_iny, region (a)(b)(c)(a perm), w053, 1203
  metricas <nombre> [...]   E1-E6 (r44_metricas.py) -> eval/val_<nombre>.json + tablas/validacion.csv
  vigilar                   bucle sobre ckpt/<corrida>/ckpt_XXXXXX.pth (r44_vigilar.py)
  comparar <nombre> <ref>   mapas pixel a pixel contra fase 0 / r38 (ref = argus-v3 | reader-v3)
  prueba <nombre>           0841 x3 y 1203 B (PRUEBA): se niega salvo que exista eval/congelados/<nombre>.json
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r44_ev_comun as F  # noqa: E402

CLAVE_VAL = "0009B_125754"
BANDA_VAL = "C"
V1203_VAL = ("C_w026", "C_w031")
V1203_CONTAM = ("A_w031", "A_w032", "A_w038")      # banda A = donante de entrenamiento: aparte, contaminadas
W053_B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
W053_ZK = ("PHerc0139/segments/20260220000000-w053_2026022021/surface-volumes/"
           "9.362um-1.2m-113keV-volume-20250728140407.zarr")
REC_PARIDAD = F.EVAL / "ref" / "rec0009B_a_31x1024x1024.npy"


def tiempo(nombre, sub, t0, **kw):
    d = dict(nombre=nombre, sub=sub, seg=round(time.time() - t0, 1), fin=time.strftime("%Y-%m-%d %H:%M:%S"),
             maquina=os.uname().nodename.split(".")[0], **kw)
    F.anexar_jsonl(F.EVAL / "tiempos.jsonl", d)
    F.log(f"[{sub} {nombre}] {d['seg']:.0f} s")
    return d


def prologo(sub, nombre):
    F.poner_log(F.EVAL / "logs" / f"{sub}_{nombre}.log")
    F.log(f"[{sub} {nombre}] inicio; carga {F.carga()} memlibre {F.mem_libre()}% pid {os.getpid()}")
    lib = F.mem_libre()
    if lib is not None and lib < F.MEM_MIN:
        F.log(f"ALTO: memoria libre {lib}% < {F.MEM_MIN}% antes de empezar")
        sys.exit(3)


# =================================================================== exportar
def cmd_exportar(a):
    import torch
    prologo("exportar", a.nombre)
    t0 = time.time()
    src = Path(a.ckpt).resolve()
    st0 = src.stat()
    try:
        ck = torch.load(str(src), map_location="cpu", weights_only=True)
        wo = True
    except Exception as e:                                   # checkpoint propio del entrenador (confiable)
        F.log(f"weights_only=True fallo ({type(e).__name__}); se carga con weights_only=False")
        ck = torch.load(str(src), map_location="cpu", weights_only=False)
        wo = False
    claves = sorted(ck.keys())
    tiene_ema = isinstance(ck.get("ema_model"), dict) and len(ck["ema_model"]) > 0
    if a.pesos == "ema":
        sel = "ema_model" if tiene_ema else "model"
        if not tiene_ema:
            F.log("AVISO: el checkpoint no trae ema_model; se exporta 'model'")
    else:
        sel = "model"

    def limpio(sd):
        out = {}
        for k, v in sd.items():
            k = k[7:] if k.startswith("module.") else k
            if k == "n_averaged":                            # artefacto de AveragedModel, si existiera
                continue
            # sin clone: .float() de un fp32 es el mismo tensor, asi se conservan los alias del state_dict
            # (conv.weight y all_modules.0.weight comparten almacenamiento) y el archivo pesa la mitad
            out[k] = v.detach().float() if hasattr(v, "is_floating_point") and v.is_floating_point() else v
        return out

    st = limpio(ck[sel])
    dtypes = sorted({str(v.dtype) for v in ck[sel].values() if hasattr(v, "dtype")})
    # distancia EMA-model (diagnostico del EMA roto del entrenador viejo)
    rel = None
    if tiene_ema and isinstance(ck.get("model"), dict):
        me, mm = limpio(ck["ema_model"]), limpio(ck["model"])
        num = den = 0.0
        for k, v in mm.items():
            if hasattr(v, "is_floating_point") and v.is_floating_point() and k in me:
                num += float(((me[k] - v) ** 2).sum())
                den += float((v ** 2).sum())
        rel = (num / max(den, 1e-30)) ** 0.5
    cfg = dict(ck["config"])
    cfg_orig = {k: cfg.get(k) for k in ("crop_size", "patch_size")}
    cfg["crop_size"] = [F.P_PROF, F.P_TESELA, F.P_TESELA]
    cfg["patch_size"] = [F.P_PROF, F.P_TESELA, F.P_TESELA]
    out = dict(model=st, config=cfg, step=ck.get("step"))
    ema_paso = ck.get("ema_optimizer_step")
    dst = F.ruta_ckpt(a.nombre)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pth.tmp")
    torch.save(out, str(tmp))
    tmp.replace(dst)
    del ck
    # carga estricta con el mismo cargador del atlas (185.cargar_lector)
    import contextlib
    import io
    F.registrar(a.nombre)
    with contextlib.redirect_stdout(io.StringIO()):
        mod_t, info = F.r185().cargar_lector(a.nombre, torch.device("cpu"))
    del mod_t
    rec = dict(nombre=a.nombre, origen=str(src), origen_bytes=st0.st_size, origen_mtime=st0.st_mtime,
               weights_only=wo, claves_origen=claves, pesos=sel, pesos_pedidos=a.pesos, dtypes_origen=dtypes,
               step=out["step"], ema_optimizer_step=ema_paso, ema_vs_model_rel_l2=rel,
               config_origen=cfg_orig, config_exportado={k: cfg[k] for k in ("crop_size", "patch_size")},
               n_tensores=len(st), sha256_pesos=F.sha256_pesos(st), sha256_archivo=F.sha256_archivo(dst),
               bytes=dst.stat().st_size, carga_estricta=info, fecha=time.strftime("%Y-%m-%d %H:%M:%S"))
    if rel is not None and rel > 0.5 and sel == "ema_model":
        F.log(f"AVISO: EMA muy lejos de model (L2 relativa {rel:.3f}): posible EMA roto")
    F.guardar_json(dst.with_suffix(".json"), rec)
    F.log(f"-> {dst.name}: pesos '{sel}', step {out['step']}, sha256 pesos {rec['sha256_pesos'][:16]}..., "
          f"archivo {rec['sha256_archivo'][:16]}..., EMA-model L2 rel {rel}")
    tiempo(a.nombre, "exportar", t0)


# =================================================================== convertir
def preparar_rec():
    """recorte de 0009B para el ejemplo de traza de r32 y para la paridad: 31 capas x 1024 x 1024 alrededor del
    sitio 0, con la ventana (a) en las capas 7..23 (orden de lectura). Sustituye al recorte de 1203 de r32."""
    if REC_PARIDAD.exists():
        return REC_PARIDAD
    D = F.R40V / "datos" / CLAVE_VAL
    prep = json.loads((F.R40V / "res" / CLAVE_VAL / "preparar.json").read_text())
    S = np.load(D / "pila.npy", mmap_mode="r")
    c, s = prep["ventanas"]["a"]
    cy, cx, _ = prep["sitios"][0]
    H, W = S.shape[1:]
    y0, x0 = int(np.clip(cy - 512, 0, H - 1024)), int(np.clip(cx - 512, 0, W - 1024))
    idx = np.arange(c - 15, c + 16)
    if s < 0:
        idx = idx[::-1]
    R = np.ascontiguousarray(np.asarray(S[idx, y0:y0 + 1024, x0:x0 + 1024]))
    REC_PARIDAD.parent.mkdir(parents=True, exist_ok=True)
    np.save(REC_PARIDAD, R)
    F.guardar_json(REC_PARIDAD.with_suffix(".json"), dict(clave=CLAVE_VAL, y0=y0, x0=x0, capas=idx.tolist(),
                                                          ventana_a=[c, s], nota="capas 7..23 = ventana (a)"))
    return REC_PARIDAD


def cmd_convertir(a):
    prologo("convertir", a.nombre)
    t0 = time.time()
    F.registrar(a.nombre)
    R = F.r32()
    R.REC = preparar_rec()
    pkg = F.ruta_pkg(a.nombre)
    if pkg.exists() and not a.forzar:
        F.log(f"ya existe {pkg.name}")
        return
    with F.Cerrojo(f"convertir {a.nombre}"):
        F.guardia_memoria()
        ns = argparse.Namespace(lector=a.nombre, variante="stem2d", parte="todo", batch=1, prec="fp16",
                                target="macOS15", sin_eager=False)
        if pkg.exists():
            shutil.rmtree(pkg)
        R.cmd_convertir(ns)
    assert pkg.exists(), pkg
    tiempo(a.nombre, "convertir", t0, pkg=str(pkg))


# =================================================================== paridad
def cmd_paridad(a):
    import torch
    prologo("paridad", a.nombre)
    t0 = time.time()
    F.registrar(a.nombre)
    m = F.r185()
    rec = np.load(preparar_rec(), mmap_mode="r")
    Z, H, W = rec.shape
    idx = m.capas(Z, F.P_PROF, "forward", 7)
    with F.Cerrojo(f"paridad {a.nombre}"):
        F.guardia_memoria()
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            mod_t, info = m.cargar_lector(a.nombre, torch.device(a.device))
        m_t, cov_t, st_t = m.inferir(mod_t, rec, None, F.P_TESELA, F.P_PASO, idx, (0, H, 0, W),
                                     torch.device(a.device), 2)
        del mod_t
        run = F.r32().RunnerCoreML(F.ruta_pkg(a.nombre), a.unidad)
        m_c, cov_c, st_c = m.inferir(run, rec, None, F.P_TESELA, F.P_PASO, idx, (0, H, 0, W),
                                     torch.device("cpu"), 2)
    assert (cov_t == cov_c).all()
    d = np.abs(m_c.astype(np.int16) - m_t.astype(np.int16))[cov_c]
    res = dict(nombre=a.nombre, recorte=str(REC_PARIDAD.relative_to(F.HERC)), torch_device=a.device,
               unidad=a.unidad, px=int(cov_c.sum()), frac_igual=float((d == 0).mean()),
               frac_le1=float((d <= 1).mean()), frac_le2=float((d <= 2).mean()), max_dif=int(d.max()),
               pearson=float(np.corrcoef(m_c[cov_c].astype(np.float64), m_t[cov_c].astype(np.float64))[0, 1]),
               sesgo=float((m_c.astype(np.int16) - m_t.astype(np.int16))[cov_c].mean()),
               frac_ge128=[float((m_c[cov_c] >= 128).mean()), float((m_t[cov_c] >= 128).mean())],
               t_torch_s=st_t["seg"], t_coreml_s=st_c["seg"], criterio="frac_le1 >= 0.999")
    res["pasa"] = bool(res["frac_le1"] >= 0.999)
    F.guardar_json(F.EVAL / "paridad" / f"{a.nombre}.json", res)
    F.log(f"paridad {a.nombre}: igual {res['frac_igual']:.5f} <=1 {res['frac_le1']:.6f} max {res['max_dif']} "
          f"-> {'PASA' if res['pasa'] else 'NO PASA'}")
    tiempo(a.nombre, "paridad", t0, pasa=res["pasa"])
    if not res["pasa"]:
        sys.exit(4)


# =================================================================== lecturas
def etiquetas(clave):
    E = np.load(F.R40V / "res" / clave / "mapas_base.npz")
    return E["valid"], E["ink"], E["sup"]


def hists_region(mp, valid, ink, sup, bloques=False):
    zona = valid & sup
    out = dict(hp=F.hist(mp[zona & ink]), hn=F.hist(mp[zona & ~ink]), hv=F.hist(mp[valid]), hz=F.hist(mp[zona]))
    if bloques:
        Bk = 192
        H, W = valid.shape
        by = (np.arange(H) // Bk)[:, None] * 1000 + (np.arange(W) // Bk)[None, :]
        ids = by[zona]
        u, inv = np.unique(ids, return_inverse=True)
        mz, iz = mp[zona], ink[zona]
        hpb = np.zeros((len(u), 256), np.int64)
        hnb = np.zeros((len(u), 256), np.int64)
        np.add.at(hpb, (inv[iz], mz[iz]), 1)
        np.add.at(hnb, (inv[~iz], mz[~iz]), 1)
        out.update(hpb=hpb, hnb=hnb)
    return out


def leer_sitios(L, clave, banda, conds, guardar_mapas, max_sitios=None, regs_ref=None):
    import r44_iny as I
    inj = I.Inyector(clave, banda)
    F.log(f"inyeccion {json.dumps(inj.info())}")
    keys = I.claves_hist(conds)
    sitios = range(len(inj.sitios)) if max_sitios is None else range(min(max_sitios, len(inj.sitios)))
    Hs = np.zeros((len(sitios), len(keys), 256), np.int32)
    mapas, regs, cov = {}, {}, []
    t_lect = t_gen = 0.0
    for i_s in sitios:
        t0 = time.time()
        WIN, REG, cvs = inj.sitio(i_s, conds)
        t1 = time.time()
        claves = list(WIN)
        mp = L.leer([WIN[c] for c in claves])
        t2 = time.time()
        t_gen += t1 - t0
        t_lect += t2 - t1
        del WIN
        M = {}
        for (cara, cd), x in zip(claves, mp):
            M[(cara, cd)] = x[I.C0, I.C0]
            if guardar_mapas:
                mapas[f"s{i_s}_{cara}{I.CFG_CARA[cara]}_{cd}"] = M[(cara, cd)]
        for ki, (cc, cond, reg) in enumerate(keys):
            R = REG[cc[0]][reg]
            Hs[i_s, ki] = F.hist(M[(cc[0], cond)][R])
        for cara, rr in REG.items():
            for rn, rm in rr.items():
                regs[f"s{i_s}_{cara}_reg_{rn}"] = rm
        cov.append(cvs)
        if i_s % 10 == 0 or i_s == len(sitios) - 1:
            F.log(f"  sitio {i_s} ({cvs['clase']}): gen {t1 - t0:.1f}s lectura {t2 - t1:.1f}s, {len(claves)} ventanas")
    if regs_ref is not None and regs_ref.exists():
        R0 = np.load(regs_ref)
        dif = [k for k in regs if k in R0.files and not np.array_equal(R0[k], regs[k])]
        assert not dif, f"regiones distintas de la referencia: {dif[:5]}"
    return dict(H=Hs, claves=[f"{cc}|{c}|{r}" for cc, c, r in keys], cov=cov, mapas=mapas, regs=regs,
                info=inj.info(), t_gen=round(t_gen, 1), t_lect=round(t_lect, 1))


def ventana_region(S, ven, cfg):
    c, s = ven[cfg]
    idx = np.arange(c - 8, c + 9)
    return np.ascontiguousarray(np.asarray(S[idx[::s]]))


def leer_region(L, clave, cfgs, guardar_mapas):
    """= f0_completo.py: (a), (b), (c) de la pila gruesa y (a) con la permutacion fija de 185."""
    D = F.R40V / "datos" / clave
    prep = json.loads((F.R40V / "res" / clave / "preparar.json").read_text())
    ven = {c: tuple(v) for c, v in prep["ventanas"].items()}
    S = np.load(D / "pila.npy", mmap_mode="r")
    valid, ink, sup = etiquetas(clave)
    perm17 = F.m185().perm_fija(17)
    out = {}
    for cfg in cfgs:
        t0 = time.time()
        base = cfg.replace("_perm", "")
        w = ventana_region(S, ven, base)
        if cfg.endswith("_perm"):
            w = np.ascontiguousarray(w[perm17])
        mp = L.leer([w])[0]
        del w
        hh = hists_region(mp, valid, ink, sup, bloques=(cfg == "a"))
        for k, v in hh.items():
            out[f"{cfg}_{k}"] = v
        if guardar_mapas:
            out[f"{cfg}_mapa"] = mp
        F.log(f"  region {clave} {cfg}: {time.time() - t0:.0f}s, f128 valid {F.f_ge(hh['hv'], 128):.4f}")
    return out


def _w053_meta(l):
    import urllib.request
    with urllib.request.urlopen(f"{W053_B}/{W053_ZK}/{l}/.zarray", timeout=60) as r:
        return json.loads(r.read())


def _w053_chunk(l, cy, cx, Z, CH=128):
    import urllib.error
    import urllib.request
    url = f"{W053_B}/{W053_ZK}/{l}/0/{cy}/{cx}"
    for t in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                b = r.read()
            return np.frombuffer(b, np.uint8).reshape(Z, CH, CH)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 * (t + 1))
        except Exception:
            time.sleep(2 * (t + 1))
    raise RuntimeError(url)


def _w053_region(l, y0, y1, x0, x1, Z, CH=128):
    from concurrent.futures import ThreadPoolExecutor
    out = np.zeros((Z, y1 - y0, x1 - x0), np.uint8)
    jobs = [(cy, cx) for cy in range(y0 // CH, -(-y1 // CH)) for cx in range(x0 // CH, -(-x1 // CH))]
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(lambda c: (c, _w053_chunk(l, c[0], c[1], Z)), jobs))
    for (cy, cx), a_ in res:
        if a_ is None:
            continue
        ya, xa = cy * CH, cx * CH
        sy0, sy1 = max(ya, y0), min(ya + CH, y1)
        sx0, sx1 = max(xa, x0), min(xa + CH, x1)
        out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a_[:, sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa]
    return out


def leer_w053(L, guardar_mapas, N=3):
    """= f0_w053.py (seleccion de ventanas en el nivel 4, capas Z0//2-8..+8 del nivel 0, valid = max en z > 0),
    leido del bucket a memoria; sin el riesgo de hueco."""
    from scipy.ndimage import uniform_filter
    t0 = time.time()
    m4 = _w053_meta(4)
    Z, H4, W4 = m4["shape"]
    v4 = _w053_region(4, 0, H4, 0, W4, Z)
    occ = v4.max(0) > 0
    w4 = 2048 // 16
    fr = uniform_filter(occ.astype(np.float32), w4, mode="constant")
    usados = np.zeros_like(occ)
    ven = []
    for _ in range(N):
        sc = np.where(usados, -1, fr)
        i = np.unravel_index(np.argmax(sc), sc.shape)
        cy, cx = int(i[0]), int(i[1])
        y0, x0 = max(0, cy - w4 // 2), max(0, cx - w4 // 2)
        y0, x0 = min(y0, H4 - w4), min(x0, W4 - w4)
        ven.append((y0 * 16, x0 * 16, float(occ[y0:y0 + w4, x0:x0 + w4].mean())))
        usados[max(0, y0 - w4 // 2):y0 + w4 + w4 // 2, max(0, x0 - w4 // 2):x0 + w4 + w4 // 2] = True
    ref = json.loads(str(np.load(F.F0 / "w053" / "w053.npz")["info"]))["ventanas"]
    assert [(v[0], v[1]) for v in ven] == [(r["y0"], r["x0"]) for r in ref], (ven, ref)
    m0 = _w053_meta(0)
    Z0 = m0["shape"][0]
    idx = np.arange(Z0 // 2 - 8, Z0 // 2 + 9)
    out = {}
    info = dict(segmento=W053_ZK, ventanas=[], capas=idx.tolist())
    for i, (y0, x0, oc) in enumerate(ven):
        t1 = time.time()
        v = _w053_region(0, y0, y0 + 2048, x0, x0 + 2048, Z0)
        win = np.ascontiguousarray(v[idx])
        valid = v.max(0) > 0
        del v
        t2 = time.time()
        mp = L.leer([win])[0]
        del win
        out[f"v{i}_hv"] = F.hist(mp[valid])
        if guardar_mapas:
            out[f"v{i}_mapa"] = mp
            out[f"v{i}_valid"] = valid
        info["ventanas"].append(dict(y0=y0, x0=x0, ocupacion_n4=oc, valid=float(valid.mean()),
                                     t_bajada=round(t2 - t1, 1), t_lectura=round(time.time() - t2, 1)))
        F.log(f"  w053 ventana {i} ({y0},{x0}): bajada {t2 - t1:.0f}s lectura {time.time() - t2:.0f}s, "
              f"f128 {F.f_ge(out[f'v{i}_hv'], 128):.4f}")
    info["seg"] = round(time.time() - t0, 1)
    out["info"] = json.dumps(info)
    return out


def leer_1203(run, vueltas, guardar_mapas, raiz=None):
    """= mapas de r38 (185.inferir con Core ML sobre pilas_int/<caso>__orig/sv.npy, sin ocupacion, ventana o7):
    fuerte = 'forward', eje = 'reverse'; zona = valid & cobertura."""
    import torch
    raiz = F.R38V if raiz is None else raiz
    m = F.r185()
    out = {}
    for v in vueltas:
        caso = f"1203_{v}"
        P = raiz / "pilas_int" / f"{caso}__orig"
        sv = np.load(P / "sv.npy", mmap_mode="r")
        valid = np.load(P / "valid.npy")
        Z, H, W = sv.shape
        for cfg, d in (("fuerte", "forward"), ("eje", "reverse")):
            t0 = time.time()
            idx = m.capas(Z, F.P_PROF, d, 7)
            m8, cov, st = m.inferir(run, sv, None, F.P_TESELA, F.P_PASO, idx, (0, H, 0, W), torch.device("cpu"), 2)
            fc = raiz / "lect" / f"{caso}__orig" / "mapas" / "cov__t384s192__full.npy"
            if fc.exists():
                assert np.array_equal(np.load(fc), cov), f"cobertura distinta de r38 en {caso}"
            zona = valid & cov
            out[f"{v}_{cfg}_hz"] = F.hist(m8[zona])
            if guardar_mapas:
                out[f"{v}_{cfg}_mapa"] = m8
            F.log(f"  1203 {v} {cfg}: {time.time() - t0:.0f}s, {st['inferidos']} teselas, "
                  f"f128 {F.f_ge(out[f'{v}_{cfg}_hz'], 128):.4f}")
    return out


# =================================================================== ligera / completa
def lector(nombre, unidad):
    pkg = F.ruta_pkg(nombre)
    assert pkg.exists(), f"falta {pkg}: corre antes 'convertir {nombre}'"
    return F.LectorCoreML(pkg, unidad)


def cmd_ligera(a):
    import r44_iny as I
    prologo("ligera", a.nombre)
    t0 = time.time()
    with F.Cerrojo(f"ligera {a.nombre}"):
        F.guardia_memoria()
        L = lector(a.nombre, a.unidad)
        s = leer_sitios(L, CLAVE_VAL, BANDA_VAL, I.LIGERA, guardar_mapas=False, max_sitios=a.max_sitios,
                        regs_ref=F.EVAL / "ref" / f"regs_{CLAVE_VAL}_{BANDA_VAL}.npz")
        t1 = time.time()
        r = leer_region(L, CLAVE_VAL, ["a"], guardar_mapas=True)
    out = F.EVAL / "ligera" / f"{a.nombre}.npz"
    info = dict(nombre=a.nombre, pkg=str(F.ruta_pkg(a.nombre).name), unidad=a.unidad, inyeccion=s["info"],
                t_sitios=round(t1 - t0, 1), t_gen=s["t_gen"], t_lect_sitios=s["t_lect"],
                t_region=round(time.time() - t1, 1), teselas=L.n_teselas, max_sitios=a.max_sitios)
    F.savez(out, sit_H=s["H"], sit_claves=json.dumps(s["claves"]), cov=json.dumps(s["cov"]),
            info=json.dumps(info), **{f"reg_{k}": v for k, v in r.items()})
    if a.max_sitios is None:
        _guardar_regs(s["regs"])
    tiempo(a.nombre, "ligera", t0, teselas=L.n_teselas, max_sitios=a.max_sitios)


def _guardar_regs(regs):
    p = F.EVAL / "ref" / f"regs_{CLAVE_VAL}_{BANDA_VAL}.npz"
    if not p.exists() and regs:
        F.savez(p, **regs)


PARTES = ("iny", "region", "w053", "1203")


def cmd_completa(a):
    import r44_iny as I
    prologo("completa", a.nombre)
    t0 = time.time()
    D = F.EVAL / "completa" / a.nombre
    D.mkdir(parents=True, exist_ok=True)
    partes = a.partes.split(",") if a.partes else list(PARTES)
    hechos = {}
    with F.Cerrojo(f"completa {a.nombre}"):
        F.guardia_memoria()
        L = lector(a.nombre, a.unidad)
        for p in partes:
            f = D / f"{p}.npz"
            if f.exists() and not a.forzar:
                F.log(f"  {p}: ya existe")
                continue
            t1 = time.time()
            n0 = L.n_teselas
            if p == "iny":
                s = leer_sitios(L, CLAVE_VAL, BANDA_VAL, I.TODAS, guardar_mapas=not a.sin_mapas,
                                max_sitios=a.max_sitios, regs_ref=F.EVAL / "ref" / f"regs_{CLAVE_VAL}_{BANDA_VAL}.npz")
                F.savez(f, sit_H=s["H"], sit_claves=json.dumps(s["claves"]), cov=json.dumps(s["cov"]),
                        info=json.dumps(dict(inyeccion=s["info"], t_gen=s["t_gen"], t_lect=s["t_lect"])),
                        **s["mapas"])
                if a.max_sitios is None:
                    _guardar_regs(s["regs"])
            elif p == "region":
                r = leer_region(L, CLAVE_VAL, ["a", "b", "c", "a_perm"], guardar_mapas=not a.sin_mapas)
                F.savez(f, **r)
            elif p == "w053":
                F.savez(f, **leer_w053(L, guardar_mapas=not a.sin_mapas))
            elif p == "1203":
                vs = list(V1203_VAL) + ([] if a.sin_contaminadas else list(V1203_CONTAM))
                r = leer_1203(L.run, vs, guardar_mapas=not a.sin_mapas)
                F.savez(f, vueltas=json.dumps(vs), **r)
            hechos[p] = dict(seg=round(time.time() - t1, 1), teselas_lector=L.n_teselas - n0)
            F.log(f"  parte {p}: {hechos[p]['seg']:.0f}s")
    F.guardar_json(D / "info.json", dict(nombre=a.nombre, partes=hechos, unidad=a.unidad,
                                          pkg=F.ruta_pkg(a.nombre).name, max_sitios=a.max_sitios,
                                          fin=time.strftime("%Y-%m-%d %H:%M:%S")))
    tiempo(a.nombre, "completa", t0, partes=hechos)


# =================================================================== metricas
def cmd_metricas(a):
    import r44_metricas as M
    F.poner_log(F.EVAL / "logs" / "metricas.log")
    for n in a.nombres:
        t0 = time.time()
        r = M.calcular(n)
        F.guardar_json(F.EVAL / f"val_{n}.json", r)
        M.imprimir(r)
        tiempo(n, "metricas", t0)
    M.escribir_csv()


# =================================================================== comparar (reproduccion de fase 0 / r38)
def cmd_comparar(a):
    """mapas del modelo `nombre` (eval/completa/<nombre>) contra los de fase 0 (iny, region, w053) y r38 (1203)
    del lector de referencia `ref`."""
    F.poner_log(F.EVAL / "logs" / f"comparar_{a.nombre}.log")
    D = F.EVAL / "completa" / a.nombre
    res = {}

    def cmp(x, y, m=None):
        x = x.astype(np.int16)
        y = y.astype(np.int16)
        d = np.abs(x - y) if m is None else np.abs(x - y)[m]
        return dict(px=int(d.size), igual=float((d == 0).mean()), le1=float((d <= 1).mean()), max=int(d.max()),
                    sesgo=float(((x - y) if m is None else (x - y)[m]).mean()))

    def acum(lst):
        px = sum(c["px"] for c in lst)
        return dict(n=len(lst), px=px, igual=sum(c["igual"] * c["px"] for c in lst) / px,
                    le1=sum(c["le1"] * c["px"] for c in lst) / px, max=max(c["max"] for c in lst))
    if (D / "iny.npz").exists():
        Z = np.load(D / "iny.npz")
        R0 = np.load(F.F0 / "iny" / "0009B_125754_val.npz")
        lst = []
        peor = None
        for k in Z.files:
            if not k.startswith("s") or "_" not in k or k in ("sit_H", "sit_claves"):
                continue
            kr = f"{k}_{a.ref}"
            if kr in R0.files:
                c = cmp(Z[k], R0[kr])
                lst.append(c)
                if peor is None or c["le1"] < peor[1]["le1"]:
                    peor = (k, c)
        res["iny"] = dict(acum(lst), peor=peor)
    if (D / "region.npz").exists():
        Z = np.load(D / "region.npz")
        R0 = np.load(F.F0 / "completo" / "0009B_125754.npz")
        valid = etiquetas(CLAVE_VAL)[0]
        res["region"] = {cfg: cmp(Z[f"{cfg}_mapa"], R0[f"{a.ref}_{cfg}"], valid)
                         for cfg in ("a", "b", "c", "a_perm") if f"{cfg}_mapa" in Z.files}
    if (D / "w053.npz").exists():
        Z = np.load(D / "w053.npz")
        R0 = np.load(F.F0 / "w053" / "w053.npz")
        res["w053"] = {f"v{i}": cmp(Z[f"v{i}_mapa"], R0[f"v{i}_{a.ref}"], R0[f"v{i}_valid"])
                       for i in range(3) if f"v{i}_mapa" in Z.files}
    if (D / "1203.npz").exists():
        Z = np.load(D / "1203.npz")
        res["1203"] = {}
        for v in json.loads(str(Z["vueltas"])):
            for cfg, d in (("fuerte", "forward"), ("eje", "reverse")):
                f = F.R38V / "lect" / f"1203_{v}__orig" / "mapas" / f"{a.ref}__{d}__o7__t384s192__full.npy"
                if f.exists() and f"{v}_{cfg}_mapa" in Z.files:
                    res["1203"][f"{v}_{cfg}"] = cmp(Z[f"{v}_{cfg}_mapa"], np.load(f))
    if (F.EVAL / "ligera" / f"{a.nombre}.npz").exists():
        Z = np.load(F.EVAL / "ligera" / f"{a.nombre}.npz")
        R0 = np.load(F.F0 / "completo" / "0009B_125754.npz")
        res["ligera_region_a"] = cmp(Z["reg_a_mapa"], R0[f"{a.ref}_a"], etiquetas(CLAVE_VAL)[0])
    F.guardar_json(F.EVAL / "reproduccion" / f"{a.nombre}_vs_{a.ref}.json", res)
    print(json.dumps(res, indent=1))


# =================================================================== prueba (bloqueada)
def cmd_prueba(a):
    import r44_prueba as P
    P.correr(a)


def cmd_vigilar(a):
    import r44_vigilar as V
    V.bucle(a)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("exportar")
    p.add_argument("ckpt")
    p.add_argument("nombre")
    p.add_argument("--pesos", default="ema", choices=["ema", "model"])
    p.set_defaults(f=cmd_exportar)
    p = sp.add_parser("convertir")
    p.add_argument("nombre")
    p.add_argument("--forzar", action="store_true")
    p.set_defaults(f=cmd_convertir)
    p = sp.add_parser("paridad")
    p.add_argument("nombre")
    p.add_argument("--device", default="cpu")
    p.add_argument("--unidad", default=F.UNIDAD)
    p.set_defaults(f=cmd_paridad)
    p = sp.add_parser("ligera")
    p.add_argument("nombre")
    p.add_argument("--unidad", default=F.UNIDAD)
    p.add_argument("--max-sitios", type=int, default=None)
    p.set_defaults(f=cmd_ligera)
    p = sp.add_parser("completa")
    p.add_argument("nombre")
    p.add_argument("--unidad", default=F.UNIDAD)
    p.add_argument("--partes", default=None, help="iny,region,w053,1203 (por defecto todas)")
    p.add_argument("--forzar", action="store_true")
    p.add_argument("--sin-mapas", action="store_true")
    p.add_argument("--sin-contaminadas", action="store_true", help="omitir las vueltas A de 1203")
    p.add_argument("--max-sitios", type=int, default=None)
    p.set_defaults(f=cmd_completa)
    p = sp.add_parser("metricas")
    p.add_argument("nombres", nargs="+")
    p.set_defaults(f=cmd_metricas)
    p = sp.add_parser("comparar")
    p.add_argument("nombre")
    p.add_argument("ref", choices=["argus-v3", "reader-v3"])
    p.set_defaults(f=cmd_comparar)
    p = sp.add_parser("prueba")
    p.add_argument("nombre")
    p.add_argument("--unidad", default=F.UNIDAD)
    p.add_argument("--partes", default=None)
    p.add_argument("--ensayo", action="store_true",
                   help="ensayo de fontaneria SOLO sobre validacion (0009B, banda C, 2 sitios): no lee prueba")
    p.set_defaults(f=cmd_prueba)
    p = sp.add_parser("vigilar")
    p.add_argument("--cada", type=int, default=60)
    p.add_argument("--una-vez", action="store_true")
    p.set_defaults(f=cmd_vigilar)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
