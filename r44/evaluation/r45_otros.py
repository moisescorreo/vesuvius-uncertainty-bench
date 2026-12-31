"""SECONDARY confirmation (r45_criterios.md): recto void and ink transplants on OneSheet Bench CT windows of PHerc1447 and PHerc0846B. Usage: out.npz reader..."""
import os; os.environ.setdefault("OMP_NUM_THREADS","4")
import sys,glob,json,numpy as np
from scipy import ndimage as ndi
sys.path.insert(0,"work/r44_eval/herc/cache/r44_train/scripts"); sys.path.insert(0,"work/r40_studio/scripts")
import r44_hn as G, r40_comun as C
from lector_ar import LectorAr
B="work/bench/onesheet-bench/data/bench/"; M="work/r44_eval/bench/"; W=dict(w058="1447",w060="1447",z11_hand_strokes_v1="0846B")
TF=[]
for f in sorted(glob.glob("work/r40_studio/res/donantes_1203/*_w*.npz")):
    z=np.load(f)
    if len(z["M"]) and len(z["Mc"]) and str(z["grupo"])=="fuerte": TF.append((z["M"],z["V"],z["Vc"],z["q"]))
ms=sys.argv[2:]; L={m:LectorAr(m) for m in ms}; H={m:[] for m in ms}; meta=[]; T={}
for s,sc in W.items():
    X=np.load(B+f"ct/{s}.npy"); lab=np.load(B+f"labels/{s}.npy"); v=X.max(0)>0; ink,sup=lab==2,lab>0; fR,_,ci=C.caras(X,np.arange(17)-8.,v); jR=np.clip(np.rint(fR+8),0,16).astype(np.int64)
    ok=np.zeros(v.shape,np.float32); u=np.kron(np.isfinite(ci["fR"]).astype(np.float32),np.ones((16,16),np.float32)); h,w=min(ok.shape[0],u.shape[0]),min(ok.shape[1],u.shape[1]); ok[:h,:w]=u[:h,:w]; qR=C.cuantiles(X,v)
    a,r=(np.load(M+f"{m}/{s}.npy")>=128*257 for m in ("argus-v3","reader-v3")); q=lambda y,x,n=64:(slice(y-n,y+n),slice(x-n,x+n))
    st=[(y,x) for y,x,t in G.sitios(ink,sup,v,ok,np.random.default_rng(40)) if t=="noink" and a[q(y,x)].mean()<=.05 and r[q(y,x)].mean()<=.05]
    g=np.zeros_like(ink); g[56:-56:24,56:-56:24]=1; cel=np.argwhere(g&(G.uf(ink,96)>=.2)&(G.uf(v,96)>=.95)); rng=np.random.default_rng(41)
    for m in ms: T[f"{m}|{s}"]=np.bincount(L[m].leer([X])[0][ink&v],minlength=256)
    band=lambda y,x: np.stack([np.take_along_axis(X[(slice(None),)+q(y,x,48)],np.clip(jR[q(y,x,48)]+k,0,16)[None],0)[0] for k in range(-4,5)]).astype(np.float32)
    for i,(y,x) in enumerate(st):
        t=TF[rng.integers(len(TF))]; j,jc=int(rng.integers(len(t[0]))),int(rng.integers(len(t[2]))); ty,tx=map(int,cel[rng.integers(len(cel))]); oy,ox=st[(i+1)%len(st)]; mt=ink[q(ty,tx,48)]
        y0,x0=(int(np.clip(c-288,0,max(0,n-576))) for c,n in ((y,X.shape[1]),(x,X.shape[2]))); cr=(slice(None),slice(y0,y0+576),slice(x0,x0+576)); win=[]
        for Mk,V,kk in ((None,)*3,(t[0][j],G.mapear(t[1][j],t[3],qR),range(1,9)),(t[0][j],G.mapear(t[2][jc],t[3],qR),range(1,9)),(np.repeat(mt[None],9,0),band(ty,tx),range(-4,5)),(np.repeat(mt[None],9,0),band(oy,ox),range(-4,5))):
            Y=X.astype(np.float32,copy=True)[:,max(0,y-70):y+70,max(0,x-70):x+70] if Mk is not None else None; Z=X[cr].copy()
            if Mk is not None:
                ya,xa=max(0,y-70),max(0,x-70); G.aplicar(Y,jR[ya:y+70,xa:x+70],y-ya,x-xa,Mk,V,list(kk),1.0); F=X.copy(); F[:,ya:y+70,xa:x+70]=np.clip(np.rint(Y),0,255).astype(np.uint8); Z=F[cr]
            win.append(np.ascontiguousarray(Z))
        fv=np.zeros(X.shape[1:],bool); fv[q(y,x,48)]=t[0][j].any(0); ft=np.zeros_like(fv); ft[q(y,x,48)]=mt; fv,ft=fv[cr[1:]],ft[cr[1:]]
        for m in ms:
            p=L[m].leer(win); H[m].append([np.bincount(p[k][f],minlength=256) for k,f in ((1,fv),(2,fv),(3,ft),(4,ft),(0,ft))])
        meta.append((sc,s,y,x))
    print(s,"sites",len(st),flush=True)
np.savez_compressed(sys.argv[1],meta=json.dumps(meta),**{"H|"+m:np.array(H[m]) for m in ms},**{"T|"+k:v for k,v in T.items()}); S=np.array([m[0] for m in meta]); w=np.array([m[1] for m in meta])
for r_ in (.8,.875):
    for sc in ("1447","0846B"):
        n=int((S==sc).sum()); idx=np.random.default_rng(42).integers(0,n,(10000,n)); ic=lambda x:"%+.3f [%+.3f, %+.3f]"%(x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5])); print(f"\nPHerc{sc}, {n} sites, {100*r_:g} % of ink"); D={}
        for m in ms:
            t={s:int(np.nonzero(T[f"{m}|{s}"][::-1].cumsum()[::-1]>=r_*T[f"{m}|{s}"].sum())[0].max()) for s in W}; f=np.array([[k[t[s]:].sum()/max(k.sum(),1) for k in h] for h,s in zip(H[m],w)])[S==sc]
            D[m]=(f[:,0]-f[:,1],f[:,2]-f[:,4],f[:,2]-f[:,3]); print(f"{m:11s} void a {ic(D[m][0])} ; ink {ic(D[m][1])} ; ink-patch {ic(D[m][2])}")
        for a,b in (("r44-A1","r44-A0"),("r44-A1s2","r44-A0s2"),("r44-r45","r44-A0b"),("r44-r45s2","r44-A0bs2")):
            if a in D and b in D: print(f"{a} - {b}: void a {ic(D[a][0]-D[b][0])} ; ink {ic(D[a][1]-D[b][1])} ; ratio {D[a][1].mean()/D[b][1].mean():.3f}")
