"""PHerc0009B: void cells pasted in r44 training (72 crops) against the 38 test sites, in scan coordinates; then A1 - A0 on sites far from training. Post hoc."""
import json,glob,numpy as np,cv2,zarr
from pathlib import Path
from scipy.spatial import cKDTree
W=Path("work/v5_voids/mallas"); T="20250919125754"; Z={}; H0=Path("work/r44_eval/herc/cache/r44_train")
def pt(s,H,Wd,y,x,r=48):
    if s not in Z: Z[s]=np.stack([cv2.imread(str(W/s/f"{c}.tif"),cv2.IMREAD_UNCHANGED) for c in "xyz"],-1)
    G=Z[s]; a,b=G.shape[0]/H,G.shape[1]/Wd; g=G[max(0,int((y-r)*a)):int(np.ceil((y+r)*a))+1,max(0,int((x-r)*b)):int(np.ceil((x+r)*b))+1].reshape(-1,3); return g[(g>0).all(1)]
mt=json.load(open(H0/"r40v/datos/0009B_125754/meta.json")); y0,_,x0,_=mt["region"]; st=[pt(T,*mt["lienzo"],y0+a,x0+b) for a,b,_ in json.load(open(H0/"r40v/res/0009B_125754/preparar.json"))["sitios"]]
P=[]; used=set(q.name for q in Path("work/r44_datos_v2/hn").glob("**/hn*_0009B_*") if q.is_dir())
fs={Path(f).parent.name:f for f in sorted(glob.glob("work/r44_train/hn/train_60/segs/*0009B*/sitios.json"))+sorted(glob.glob("work/r44_train/hn/train/segs/*0009B*/sitios.json"))}
for n,f in fs.items():
    j=json.load(open(f)); a=zarr.open(f"work/r44_train/sv/0009B/{j['seg']}/sv.zarr",mode="r"); a=a["0"] if hasattr(a,"keys") else a
    P+= [pt(j["seg"],*a.shape[1:],j["y0"]+s["cy"],j["x0"]+s["cx"]) for s in j["sitios"] if s["cell"]=="gap_noink"]
print("0009B crops",len(fs),"in the corrected set",len(used),"void cells",len(P)); k=cKDTree(np.concatenate(P)); d=np.array([k.query(p)[0].min() for p in st]); print("site to nearest void cell, voxels, sorted:",np.round(np.sort(d)).astype(int).tolist())
near=np.load("work/v5_voids/r44_dist.npy"); import csv
V={}
for r in csv.DictReader(open("work/release_test/site_values.csv")):
    if r["scroll"]=="PHerc0009B" and r["ink_found_pct"]=="80.0": V[r["reader"],r["contrast"],int(r["site"])]=float(r["difference"])
rng=np.random.default_rng(42)
for name,s in (("nearest supervised training papyrus >= 21 voxels",near[:,1]>=21),("median distance >= 21 voxels",near[:,0]>=21),("median distance >= 10 voxels",near[:,0]>=10),("nearest void cell >= 21 voxels",d>=21),("closer than 21 (median)",near[:,0]<21)):
    i=np.nonzero(s)[0]; idx=rng.integers(0,len(i),(10000,len(i))); o=[]
    for a,b in (("r44-A1","r44-A0"),("r44-A1s2","r44-A0s2")):
        for c in ("void_recto","void_verso"):
            u,w=(np.array([V[m,c,q] for q in i]) for m in (a,b)); e=u-w; o.append("%s %s A1 %+.3f A0 %+.3f diff %+.3f [%+.3f, %+.3f]"%(a[4:],c[5:],np.nanmean(u),np.nanmean(w),np.nanmean(e),*np.nanpercentile(np.nanmean(e[idx],1),[2.5,97.5])))
    print(name,"n",len(i),":"," ; ".join(o))
