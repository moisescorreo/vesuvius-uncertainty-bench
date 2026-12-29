# 0841_w00, 47 sites: Argus V3, Reader V3, r44 A0/A1 (and seed 2 if read) at the threshold that finds 80 % / 87.5 % of labelled ink; paired A1-A0.
import sys, json, glob, numpy as np
R="work/r40_studio/"; K="0841_w00"; E=np.load(R+f"datos/{K}/etiquetas.npz"); valid=np.load(R+f"datos/{K}/valid.npy")>0
ink=E["ink"]>127; sup=E["sup"]>0 if "sup" in E else np.ones_like(ink); z=sup&valid
T={}; ms=[]
for f in sys.argv[1:]:
    q=np.load(R+f"res/{K}/{f}"); C=json.loads(str(q["conds"])); G=json.loads(str(q["regs"]))
    for m in dict.fromkeys(q["lector"].tolist()):
        ms.append(m)
        for a,c,s,g,h,l in zip(q["cond"],q["cfg"],q["sitio"],q["region"],q["hist"],q["lector"]):
            if l==m: T[m,int(a),int(c),int(g),int(s)]=h.astype(float)
P=(("void a","hF","pF","FF",0),("void c","hF","pF","FF",2),("own a","hown","pown","Fown",0),("own c","hown","pown","Fown",2),("ink","tinta","base","Ftinta",0),("ink's patch","ptinta","base","Ftinta",0),("ink-patch","tinta","ptinta","Ftinta",0))
n=1+max(k[4] for k in T); idx=np.random.default_rng(42).integers(0,n,(10000,n))
def ic(x): return "%+.3f [%+.3f, %+.3f]"%(np.nanmean(x),*np.nanpercentile(np.nanmean(x[idx],1),[2.5,97.5]))
sh=lambda x: np.bincount(x,minlength=256)[::-1].cumsum()[::-1]/x.size
for r in (.8,.875):
    print(f"\n{100*r:g} % of ink, n {n}"); X={}
    for m in ms:
        mp=np.load(R+f"res/{K}/{m}_a.npy"); I,N=sh(mp[z&ink]),sh(mp[z&~ink]); t=int(np.nonzero(I>=r)[0].max()); b=round(t/4)
        hi=np.bincount(mp[z&ink],minlength=256); hn=np.bincount(mp[z&~ink],minlength=256); auc=((hn.cumsum()-hn/2)*hi).sum()/hi.sum()/hn.sum()
        f=lambda c,g,k: np.array([(lambda h: h[b:].sum()/h.sum() if h is not None and h.sum() else np.nan)(T.get((m,C[c],k,G[g],s))) for s in range(n)])
        X[m]={p[0]:f(p[1],p[3],p[4])-f(p[2],p[3],p[4]) for p in P}
        print(f"{m:10s} t {t:3d} (sites {4*b}) AUC {auc:.4f} blank {100*N[t]:.2f}% "," ; ".join(f"{p} {ic(x)}" for p,x in X[m].items()))
    for a,b_ in (("r44-A1","r44-A0"),("r44-A1s2","r44-A0s2")):
        if a in X and b_ in X: print(f"{a} - {b_}: "," ; ".join(f"{p} {ic(X[a][p]-X[b_][p])}" for p in X[a]))
