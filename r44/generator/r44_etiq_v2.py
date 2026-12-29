"""Corrected label tree for r44 (new folder; nothing of November is edited). See r44_desvios.md, deviation 6."""
import os,sys,csv,glob,json,shutil,hashlib
os.environ["OMP_NUM_THREADS"]="1"
import zarr,numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
O="work/r44_train/labels/reader-v2-labels"; N="work/etiq_corregidas/stage2/set-v2/labels-cropped"; T="work/r44_datos_v2/labels"; HO="work/r44_train/hn/train/segs"; HN="work/r44_datos_v2/hn/segs"
BOX={r["segment"]:r for r in csv.DictReader(open("work/etiq_corregidas/rebuild-inputs.csv"))}
RIG={"0009B":(-7,-7),"0139":(-8,-7),"0500P2":(-8,-8),"0814":(-8,-7),"0343P":(-7,-7)}
def nuevo(src,dst):
    os.makedirs(dst+"/0"); [shutil.copy(f"{src}/{m}",f"{dst}/{m}") for m in (".zgroup",".zattrs") if os.path.exists(f"{src}/{m}")]
    [shutil.copy(f"{src}/0/{m}",f"{dst}/0/{m}") for m in (".zarray",".zattrs") if os.path.exists(f"{src}/0/{m}")]
    return zarr.open(dst,mode="r+")["0"]
def plano(a):
    z=a.shape[0]//2; x=np.asarray(a[z])
    return z,x
def seg(o):
    sc,s=o.split("/")[-2:]; r=[]
    for t in ("inklabels","supervision_mask"):
        src=f"{o}/{s}_{t}.zarr"; a=zarr.open(src,mode="r")["0"]; z,x=plano(a); assert x.any(),(s,t)
        n=glob.glob(f"{N}/e*/{s}/{s}_{t}.zarr"); y=np.zeros_like(x)
        if n:
            b=zarr.open(n[0],mode="r")["0"]; zb,q=plano(b); assert q.any()
            c=[int(v) for v in BOX[s]["box"].split()]; assert [int(v) for v in BOX[s]["canvas"].split("x")]==list(x.shape),s
            assert q.shape==(c[1]-c[0],c[3]-c[2]),(s,q.shape,c); y[c[0]:c[1],c[2]:c[3]]=q; m="publicada"
        else:
            dy,dx=RIG[sc]; H,W=x.shape; y[:H+dy,:W+dx]=x[-dy:,-dx:]; m="rigida"
        w=nuevo(src,f"{T}/{sc}/{s}/{s}_{t}.zarr"); w[z]=y
        P=x>0;Q=y>0; i,j=np.nonzero(P); a0=max(0,min(int(np.median(i))-1024,P.shape[0]-2048)); b0=max(0,min(int(np.median(j))-1024,P.shape[1]-2048))
        p=P[a0:a0+2048,b0:b0+2048].astype(np.float32); k=Q[a0:a0+2048,b0:b0+2048].astype(np.float32)
        f=np.fft.irfft2(np.fft.rfft2(k,(2048,2048))*np.conj(np.fft.rfft2(p,(2048,2048)))); u=np.unravel_index(f.argmax(),f.shape)
        r.append([t,m,[int((v+1024)%2048-1024) for v in u],int(P.sum()),int(Q.sum())])
    return sc,s,r
def hn(h):
    s=os.path.basename(h); J=json.load(open(h+"/sitios.json")); L,H,W=J["shape"]; y0,x0=J["y0"],J["x0"]
    sg=glob.glob(f"{T}/{J['obj']}/{J['seg']}*")[0]; g=os.path.basename(sg); w=(slice(y0,y0+H),slice(x0,x0+W)); rd=lambda b,t:np.asarray((lambda a:a[a.shape[0]//2])(zarr.open(f"{b}_{t}.zarr",mode="r")["0"])[w])>0
    ob=f"{O}/{J['obj']}/{g}/{g}"; hz=lambda t:np.asarray(zarr.open(f"{h}/{s}_{t}.zarr",mode="r")["0"][L//2])>0
    assert np.array_equal(rd(ob,"inklabels"),hz("inklabels")),s
    cen=np.zeros((H,W),bool)
    for q in J["sitios"]: cen[q["cy"]-y0,q["cx"]-x0]=1
    vec=ndi.binary_dilation(cen,iterations=96)
    # valid = column with any non-zero voxel, as November; its supervision must be reproduced exactly with the old labels
    from_sv=np.asarray(zarr.open(f"{h}/sv.zarr",mode="r")["0"][:]).max(0)>0
    old=rd(ob,"supervision_mask")&vec&from_sv; d=int((old!=hz("supervision_mask")).sum())
    ink,sup=rd(f"{sg}/{g}","inklabels"),rd(f"{sg}/{g}","supervision_mask")&vec&from_sv
    for t,v in (("inklabels",ink),("supervision_mask",sup)): nuevo(f"{h}/{s}_{t}.zarr",f"{HN}/{s}/{s}_{t}.zarr")[L//2]=v.astype(np.uint8)*255
    # sites meant to be blank must stay blank under the corrected labels
    bad=sum(bool(ink[max(0,q["cy"]-y0-48):q["cy"]-y0+48,max(0,q["cx"]-x0-48):q["cx"]-x0+48].any()) for q in J["sitios"] if q["cell"].endswith("noink"))
    return s,d,int(hz("supervision_mask").sum()),int(sup.sum()),bad,len(J["sitios"])
if __name__=="__main__":
    f=dict(seg=seg,hn=hn)[sys.argv[1]]; L=[d for d in sorted(glob.glob(O+"/*/*" if sys.argv[1]=="seg" else HO+"/*")) if "/0172/" not in d]
    with ProcessPoolExecutor(12) as ex: R=list(ex.map(f,L))
    json.dump(R,open(f"work/r44_datos_v2/{sys.argv[1]}.json","w"))
    for r in R: print(*r)
