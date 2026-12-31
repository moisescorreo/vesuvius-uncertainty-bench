"""r44 on PHerc0009B: how close are the test sites to supervised training papyrus and to the training void cells, in scan coordinates. Geometry only."""
import json,glob,zarr,numpy as np,cv2
from pathlib import Path
from scipy.spatial import cKDTree
W=Path("work/v5_voids/mallas"); T="20250919125754"; Z={}
def malla(s):
    if s not in Z: Z[s]=np.stack([cv2.resize(cv2.imread(str(W/s/f"{c}.tif"),cv2.IMREAD_UNCHANGED),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST) for c in "xyz"],-1)
    return Z[s]
R="work/r44_eval/herc/cache/r44_train/r40v/"; mt=json.load(open(R+"datos/0009B_125754/meta.json")); y0,_,x0,_=mt["region"]; Hc,Wc=mt["lienzo"]
def sq(s,H,Wd,y,x,r):
    G=malla(s); a,b=G.shape[0]/H,G.shape[1]/Wd; g=G[max(0,int((y-r)*a)):int(np.ceil((y+r)*a)),max(0,int((x-r)*b)):int(np.ceil((x+r)*b))].reshape(-1,3); return g[(g>0).all(1)]
st=[sq(T,Hc,Wc,y0+a,x0+b,48) for a,b,_ in json.load(open(R+"res/0009B_125754/preparar.json"))["sitios"]]
sup=[]; dims={}
for d in sorted(Path("work/r44_datos_v2/labels/0009B").iterdir()):
    s=d.name
    if s==T: print("test segment has labels here!"); continue
    b=zarr.open(str(d/f"{s}_supervision_mask.zarr"),mode="r"); b=b["0"] if hasattr(b,"keys") else b; m=np.asarray(b[b.shape[0]//2,::10,::10])>0; dims[s]=b.shape[1:]; G=malla(s); g=G[:m.shape[0],:m.shape[1]]; m=m[:g.shape[0],:g.shape[1]]; q=g[m]; sup.append(q[(q>0).all(1)])
k=cKDTree(np.concatenate(sup)); d=np.array([np.median(k.query(p)[0]) if len(p) else np.nan for p in st]); mn=np.array([k.query(p)[0].min() if len(p) else np.nan for p in st])
print("site to SUPERVISED training surface: median distance of the site's vertices, voxels:",np.round(np.sort(d),1).tolist()); [print(f"  sites with median under {t}: {(d<t).sum()}/38; nearest under {t}: {(mn<t).sum()}/38") for t in (3,6,10,21)]
f=sorted(glob.glob("work/r44_train/hn/train*/segs/*0009B*/sitios.json")); print(len(f),"0009B void crops"); print(open(f[0]).read()[:700]); import os; print(os.listdir(os.path.dirname(f[0])))
np.save("work/v5_voids/r44_dist.npy",np.c_[d,mn])
