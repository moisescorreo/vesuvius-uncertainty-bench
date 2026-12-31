"""r44: all models at equal ink found, on PHerc0009B (38 sites + region). Labels: as published, moved (-7,-7), and at each
model's best offset (same grid for all). Site contrasts use the threshold per model that finds the given share of ink."""
import sys, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
H = "work/r44_eval/herc/cache/r44_train"; sys.path.insert(0, H + "/scripts")
import r44_metricas as M
C = H + "/eval/completa/"; ms = [m for m in sys.argv[1:]]
valid, ink, sup = M._etq()
def mover(a, dy, dx):
    b = np.zeros_like(a); h, w = a.shape
    b[max(dy,0):h+min(dy,0), max(dx,0):w+min(dx,0)] = a[max(-dy,0):h+min(-dy,0), max(-dx,0):w+min(-dx,0)]; return b
mapa = {m: np.load(C+m+"/region.npz")["a_mapa"] for m in ms}
def hist(mp, d):
    i, z = mover(ink, *d), valid & mover(sup, *d); return np.bincount(mp[z&i], minlength=256), np.bincount(mp[z&~i], minlength=256)
def met(hp, hn):
    tp, fp = np.r_[0, hp[::-1].cumsum()]/hp.sum(), np.r_[0, hn[::-1].cumsum()]/hn.sum()
    P = hp[::-1].cumsum(); N = hn[::-1].cumsum(); pr = P/np.maximum(P+N, 1)
    return np.trapezoid(tp, fp), float((np.diff(tp)*pr).sum())
def tau(hp, r): c = hp[::-1].cumsum()[::-1]/hp.sum(); return int(np.where(c >= r)[0].max())
ge = lambda h, t: h[..., t:].sum(-1)/np.maximum(h.sum(-1), 1)
G = [(a, b) for a in range(-16, 17, 2) for b in range(-16, 17, 2)]; R = {}
for m in ms:
    with ThreadPoolExecutor(8) as ex: hs = list(ex.map(lambda d: hist(mapa[m], d), G))
    a = [met(*h)[0] for h in hs]; k = int(np.argmax(a)); R[m] = {"pub": hist(mapa[m], (0, 0)), "mov": hist(mapa[m], (-7, -7)), "mejor": hs[k], "d": G[k]}
print("REGION (labels: AUC / AP / false ink at 80 % and 87.5 % of ink)")
for m in ms:
    print(f"{m:10s}", " | ".join(f"{e} {'%s' % (R[m]['d'],) if e=='mejor' else ''} {met(*R[m][e])[0]:.4f} {met(*R[m][e])[1]:.4f} "
      + " ".join(f"{100*ge(R[m][e][1], tau(R[m][e][0], r)):.2f}%" for r in (.8, .875)) for e in ("pub", "mov", "mejor")))
rng = np.random.default_rng(42); S = {}; idx = None
for m in ms:
    z = np.load(C+m+"/iny.npz"); S[m] = (z["sit_H"], json.loads(str(z["sit_claves"])))
n = len(S[ms[0]][0]); idx = rng.integers(0, n, (10000, n))
P = {"void a": ("Ra|hF|FF", "Ra|pF|FF"), "void c": ("Vc|hF|FF", "Vc|pF|FF"), "own a": ("Ra|hown|Fown", "Ra|pown|Fown"), "own c": ("Vc|hown|Fown", "Vc|pown|Fown"),
     "ink": ("Ra|tinta|Ftinta", "Ra|base|Ftinta"), "ink's patch": ("Ra|ptinta|Ftinta", "Ra|base|Ftinta"), "ink-patch": ("Ra|tinta|Ftinta", "Ra|ptinta|Ftinta"),
     "blank->patch a": ("Ra|pF|FF", "Ra|base|FF")}
ic = lambda x: "%+.3f [%+.3f, %+.3f]" % (np.nanmean(x), *np.nanpercentile(np.nanmean(x[idx], 1), [2.5, 97.5]))
for e in ("pub", "mov"):
  for r in (.8, .875):
    print(f"\nSITES, labels {e}, {100*r:g} % of ink"); X = {}
    for m in ms:
        t = tau(R[m][e][0], r); Hh, K = S[m]; f = lambda k: np.where(Hh[:, K.index(k)].sum(-1) > 0, ge(Hh[:, K.index(k)], t), np.nan)
        X[m] = {p: f(a)-f(b) for p, (a, b) in P.items()}
        print(f"{m:10s} t {t:3d} blank {np.nanmean(f('Ra|base|FF')):.3f} ", " ; ".join(f"{p} {ic(x)}" for p, x in X[m].items()))
    for u, w in (("r44-A1", "r44-A0"), ("r44-A1s2", "r44-A0s2"), ("r44-r45", "r44-A0b"), ("r44-r45s2", "r44-A0bs2"), ("r44-A1", "v5"), ("r44-A1s2", "v5"), ("r44-A1", "studio"), ("r44-A1s2", "studio")):
        if u in X and w in X: print(f"{u} - {w}", " ; ".join(f"{p} {ic(X[u][p]-X[w][p])}" for p in P))
# paired block bootstrap, false ink A1 - A0 at equal ink (published labels; threshold refitted in each resample)
B = {m: {k: np.load(C+m+"/region.npz")["a_"+k] for k in ("hpb", "hnb")} for m in ms}; nb = len(B[ms[0]]["hpb"]); bi = rng.integers(0, nb, (2000, nb))
for r in (.8, .875):
    F = {m: np.array([ge(B[m]["hnb"][i].sum(0), tau(B[m]["hpb"][i].sum(0), r)) for i in bi]) for m in ms}
    for u, w in (("r44-A1", "r44-A0"), ("r44-A1s2", "r44-A0s2"), ("r44-r45", "r44-A0b"), ("r44-r45s2", "r44-A0bs2"), ("r44-A1", "studio"), ("r44-A1s2", "studio")):
        if u in F and w in F: print(f"false ink at {r}: {u} - {w}: {100*np.mean(F[u]-F[w]):+.2f} points, 95 % CI", np.round(100*np.percentile(F[u]-F[w], [2.5, 97.5]), 2))
