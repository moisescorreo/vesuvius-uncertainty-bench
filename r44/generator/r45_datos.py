"""r45 data: A1's 72 void crops plus 280 pairs of new cells on free blank sites (>= 192 px from every void site):
  ink_blank: real labelled ink of a TRAINING segment of the same scroll (face-4..face+4) pasted on blank, labelled ink
  free_blank: same mask, band, edge, rotation, filled from a blank cell of the same scroll, labelled 0
Edge distribution as the voids: sigma U(0.5,2), 30 % whole band (mask dilated 3 px). Control A0b: same cells pasted on the crops WITHOUT voids.
Labels: corrected (v2). Unchanged chunks are symlinks to r44's files, which are never written. Donors are listed in pares.json."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,json,glob,shutil,zarr,zlib,numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"work/r44_eval/herc/cache/r44_train/scripts")
import r44_hn as G, r40_comun as C
B="work/r44_train/hn/train/segs/"; N="work/r44_datos_v2/hn/segs/"; CL="work/r44_datos_v2/hn_limpio/"; T="work/r44_datos_v2/labels"; O="work/r45_datos/"
KK=list(range(-4,5)); NP=280
def lee(s):
    J=json.load(open(B+s+"/sitios.json")); L,H,W=J["shape"]; y0,x0=J["y0"],J["x0"]; o=J["obj"]
    X=np.asarray(zarr.open(CL+s+"/sv.zarr",mode="r")["0"][:]); sg=glob.glob(f"{T}/{o}/{J['seg']}*")[0]; g=os.path.basename(sg)
    r=lambda t:(lambda a:np.asarray(a[a.shape[0]//2,y0:y0+H,x0:x0+W])>0)(zarr.open(f"{sg}/{g}_{t}.zarr",mode="r")["0"])
    ink,sup=r("inklabels"),r("supervision_mask"); valid=X.max(0)>0
    fR,_,ci=C.caras(X,np.arange(L)-(L-1)/2.,valid); jR=np.clip(np.rint(fR+(L-1)/2.),0,L-1).astype(np.int64)
    ok=np.zeros((H,W),np.float32); u=np.kron(np.isfinite(ci["fR"]).astype(np.float32),np.ones((16,16),np.float32)); ok[:u.shape[0],:u.shape[1]]=u[:H,:W]
    return J,X,ink,sup,valid,jR,ok
def banda(X,jR,y,x):
    q=(slice(y-48,y+48),slice(x-48,x+48)); return np.stack([np.take_along_axis(X[:,q[0],q[1]],np.clip(jR[q]+k,0,X.shape[0]-1)[None],0)[0] for k in KK])
def fase1(s):
    J,X,ink,sup,valid,jR,ok=lee(s); y0,x0=J["y0"],J["x0"]; rng=np.random.default_rng(zlib.crc32(("r45"+s).encode())); ex=[(q["cy"]-y0,q["cx"]-x0) for q in J["sitios"]]; lib=[]
    for y,x,t in G.sitios(ink,sup,valid,ok,rng,spacing=48):
        if t=="noink" and all(max(abs(y-a),abs(x-b))>=192 for a,b in ex+lib): lib.append((y,x))
    g=np.zeros_like(ink); g[56:-56:24,56:-56:24]=1; base=g&(G.uf(sup,96)>=.95)&(G.uf(ok,96)>=.6)&(G.uf(valid,96)>=.99)
    lejos=G.uf(ndi.binary_dilation(ink,iterations=40),96)==0
    def elige(m,n):
        c=np.argwhere(m); o=[]
        for i in rng.permutation(len(c)):
            y,x=map(int,c[i])
            if all(max(abs(y-a),abs(x-b))>=96 for a,b in o): o.append((y,x))
            if len(o)>=n: break
        return o
    di=[(y,x,ink[y-48:y+48,x-48:x+48].copy(),banda(X,jR,y,x)) for y,x in elige(base&(G.uf(ink,96)>=.2),20)]; dl=[(y,x,banda(X,jR,y,x)) for y,x in elige(base&lejos,20)]
    return s,J["obj"],J["seg"],(y0,x0),lib,di,dl,C.cuantiles(X,valid)
def pegar(s,lista):
    J,X,ink,sup,valid,jR,ok=lee(s); H,W=ink.shape; L=X.shape[0]; V=np.asarray(zarr.open(B+s+"/sv.zarr",mode="r")["0"][:]); qR=C.cuantiles(X,valid)
    li=np.asarray(zarr.open(N+f"{s}/{s}_inklabels.zarr",mode="r")["0"][L//2])>0; ls=np.asarray(zarr.open(N+f"{s}/{s}_supervision_mask.zarr",mode="r")["0"][L//2])>0
    a1,a0=V.astype(np.float32),X.astype(np.float32); cen=np.zeros((H,W),bool); reg=0; toc=np.zeros((H,W),bool)
    for y,x,cel,mk,val,qd,sg,t2,k,fl in lista:
        mk,val=G.orientar([mk,val],k,fl); m=ndi.binary_dilation(mk,iterations=3) if t2 else mk; M=np.repeat(m[None],len(KK),0); v=G.mapear(val,qd,qR); q=(slice(y-48,y+48),slice(x-48,x+48))
        assert not li[q].any() and np.array_equal(V[:,y-60:y+60,x-60:x+60],X[:,y-60:y+60,x-60:x+60]),(s,y,x)
        for A in (a1,a0): G.aplicar(A,jR,y,x,M,v,KK,sg)
        if cel=="ink_blank": li[q]|=mk
        cen[y,x]=1; toc[y-60:y+60,x-60:x+60]=1
    ls|=sup&valid&ndi.binary_dilation(cen,iterations=96)
    def escribe(dst,src,arr,orig):
        os.makedirs(dst+"/0"); [shutil.copy(f"{src}/{m}",f"{dst}/{m}") for m in (".zgroup",".zattrs","0/.zarray","0/.zattrs") if os.path.exists(f"{src}/{m}")]
        ch=(orig!=arr).any(0); assert not (ch&~toc).any(); w=zarr.open(dst,mode="r+")["0"]; n=0
        for cy in range(0,H,128):
            for cx in range(0,W,128):
                q=(slice(cy,min(H,cy+128)),slice(cx,min(W,cx+128)))
                if ch[q].any(): w[:,q[0],q[1]]=arr[:,q[0],q[1]]; n+=1
                else:
                    f=f"0/0/{cy//128}/{cx//128}"
                    if os.path.exists(f"{src}/{f}"): os.makedirs(os.path.dirname(f"{dst}/{f}"),exist_ok=True); os.symlink(f"{src}/{f}",f"{dst}/{f}")
        assert np.array_equal(np.asarray(zarr.open(dst,mode="r")["0"][:]),arr); return n
    u=lambda A:np.clip(np.rint(A),0,255).astype(np.uint8); a1,a0=u(a1),u(a0); n1=escribe(O+f"sv/{s}/sv.zarr",B+s+"/sv.zarr",a1,V); n0=escribe(O+f"sv_limpio/{s}/sv.zarr",CL+s+"/sv.zarr",a0,X)
    for t,v in (("inklabels",li),("supervision_mask",ls)):
        d,o_=O+f"segs/{s}/{s}_{t}.zarr",N+f"{s}/{s}_{t}.zarr"; shutil.copytree(o_,d); zarr.open(d,mode="r+")["0"][L//2]=v.astype(np.uint8)*255
    return s,len(lista),n1,n0,int(li.sum()),int(ls.sum())
if __name__=="__main__":
    assert not os.path.exists(O),O; os.makedirs(O); S=sorted(os.listdir(B)); rng=np.random.default_rng(45)
    with ProcessPoolExecutor(8) as ex: F=list(ex.map(fase1,S))
    P={s:[] for s in S}; reg=[]; esc=sorted({f[1] for f in F}); lib={o:[(f[0],y,x) for f in F if f[1]==o for y,x in f[4]] for o in esc}
    n={o:0 for o in esc}                                   # pairs per scroll: as even as the free sites allow
    while sum(n.values())<NP:
        c=[o for o in esc if 2*(n[o]+1)<=len(lib[o])]; o=min(c,key=lambda o:n[o]); n[o]+=1
    usos={}
    for o in esc:
        l=lib[o]; rng.shuffle(l); di=[(f[0],f[2],f[3],*d,f[7]) for f in F if f[1]==o for d in f[5]]; dl=[(f[0],f[2],f[3],*d,f[7]) for f in F if f[1]==o for d in f[6]]; ui,ul=np.zeros(len(di),int),np.zeros(len(dl),int)
        def toma(L_,u,no):
            c=[i for i in range(len(L_)) if L_[i][0]!=no] or list(range(len(L_))); m=min(u[i] for i in c); i=int(rng.choice([i for i in c if u[i]==m])); u[i]+=1; return L_[i]
        for j in range(n[o]):
            a,b=l[2*j],l[2*j+1]; d=toma(di,ui,a[0]); e=toma(dl,ul,b[0]); sg,t2,k,fl=float(rng.uniform(.5,2)),bool(rng.random()<.3),int(rng.integers(4)),bool(rng.integers(2))
            P[a[0]].append((a[1],a[2],"ink_blank",d[5],d[6],d[7],sg,t2,k,fl)); P[b[0]].append((b[1],b[2],"free_blank",d[5],e[5],e[6],sg,t2,k,fl))
            reg.append(dict(scroll=o,ink_site=[a[0],a[1],a[2]],ink_donor=[d[1],d[2][0]+d[3],d[2][1]+d[4]],free_site=[b[0],b[1],b[2]],free_donor=[e[1],e[2][0]+e[3],e[2][1]+e[4]],sigma=round(sg,3),band=t2,rot=k,flip=fl,ink_share=round(float(d[5].mean()),3)))
        usos[o]=[int(ui.max()),len(di),int(ul.max()),len(dl)]
    don=sorted({r["ink_donor"][0] for r in reg}|{r["free_donor"][0] for r in reg}); assert not any("125754" in d for d in don) and not any(r["scroll"]=="0841" for r in reg)
    json.dump(dict(pairs=reg,per_scroll=n,donor_segments=don),open(O+"pares.json","w"),indent=1)
    print("pairs",n,"uses [max ink,n ink,max free,n free]",usos,"donor segments",len(don))
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(pegar,S,[P[s] for s in S]))
    print("crops",len(R),"cells",sum(r[1] for r in R),"rewritten chunks",sum(r[2] for r in R),sum(r[3] for r in R),"ink px",sum(r[4] for r in R),"supervised px",sum(r[5] for r in R)); print("DATA_OK")
