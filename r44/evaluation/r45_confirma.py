"""PRIMARY confirmation (r45_criterios.md): 0841_022814 (42 sites) + 0841_214732 (50), pooled, threshold per model and segment. Usage: tag reader..."""
import sys,json,numpy as np
R="work/r40_studio/"; tag=sys.argv[1]; KS=("0841_022814","0841_214732"); rng=np.random.default_rng(42); sh=lambda x: np.bincount(x,minlength=256)[::-1].cumsum()[::-1]/x.size
P=(("void a","hF","pF","FF",0),("void c","hF","pF","FF",2),("own a","hown","pown","Fown",0),("own c","hown","pown","Fown",2),("ink","tinta","base","Ftinta",0),("ink's patch","ptinta","base","Ftinta",0),("ink-patch","tinta","ptinta","Ftinta",0))
Q={}; E={}; ms=[]; nS={}
for K in KS:
    q=np.load(R+f"res/{K}/iny_{tag}.npz"); C=json.loads(str(q["conds"])); G=json.loads(str(q["regs"])); nS[K]=int(q["sitio"].max())+1
    for a,c,s,g,h,l in zip(q["cond"],q["cfg"],q["sitio"],q["region"],q["hist"],q["lector"]): Q[K,str(l),int(c),int(s),int(a),int(g)]=h.astype(float)
    ms=list(dict.fromkeys(q["lector"].tolist())); e=np.load(R+f"datos/{K}/etiquetas.npz"); v=np.load(R+f"datos/{K}/valid.npy")>0; i=e["ink"]>127; z=v&(e["sup"]>0); E[K]=(z&i,z&~i,C,G)
print("sites",nS); idx=np.hstack([rng.integers(0,nS[KS[0]],(10000,nS[KS[0]])),nS[KS[0]]+rng.integers(0,nS[KS[1]],(10000,nS[KS[1]]))])
ic=lambda x:"%+.3f [%+.3f, %+.3f]"%(np.nanmean(x),*np.nanpercentile(np.nanmean(x[idx],1),[2.5,97.5]))
for r in (.8,.875):
    print(f"\n{100*r:g} % of ink"); X={}; Z={}
    for m in ms:
        o={p[0]:[] for p in P}; bl=[]; au=[]; ts=[]
        for K in KS:
            I,N,C,G=E[K]; mp=np.load(R+f"res/{K}/{m}_a.npy"); t=int(np.nonzero(sh(mp[I])>=r)[0].max()); b=round(t/4); ts.append(t); bl.append(100*sh(mp[N])[t]); hi,hn=(np.bincount(mp[w],minlength=256) for w in (I,N)); au.append(((hn.cumsum()-hn/2)*hi).sum()/hi.sum()/hn.sum())
            f=lambda c,g,k: np.array([(lambda h: h[b:].sum()/h.sum() if h is not None and h.sum() else np.nan)(Q.get((K,m,k,s,C[c],G[g]))) for s in range(nS[K])])
            for p in P: o[p[0]].append(f(p[1],p[3],p[4])-f(p[2],p[3],p[4]))
        X[m]={p:np.concatenate(v) for p,v in o.items()}; Z[m]=(np.mean(bl),np.mean(au)); print(f"{m:11s} t {ts} AUC {Z[m][1]:.4f} blank {Z[m][0]:.2f}% "," ; ".join(f"{p} {ic(x)}" for p,x in X[m].items()))
    for a,b in (("r44-A1","r44-A0"),("r44-A1s2","r44-A0s2"),("r44-r45","r44-A0b"),("r44-r45s2","r44-A0bs2")):
        if a in X and b in X:
            ra=np.nanmean(X[a]["ink"][idx],1)/np.nanmean(X[b]["ink"][idx],1); print(f"{a} - {b}: "," ; ".join(f"{p} {ic(X[a][p]-X[b][p])}" for p in X[a]),f"; INK RATIO {np.nanmean(X[a]['ink'])/np.nanmean(X[b]['ink']):.3f} [{np.percentile(ra,2.5):.3f}, {np.percentile(ra,97.5):.3f}] ; blank {Z[a][0]-Z[b][0]:+.2f} points ; AUC {Z[a][1]-Z[b][1]:+.4f}")
