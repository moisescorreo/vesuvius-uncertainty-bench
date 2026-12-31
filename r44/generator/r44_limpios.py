"""A0's filler crops: the same windows as the 72 void crops of A1, cut from the original volumes (no injected void). Masks are A1's."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import zarr,numpy as np,glob,json,shutil
from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
H="work/r44_train/hn/train/segs"; T="work/r44_datos_v2/hn_limpio"; R="work/r44_runs_v2"
def f(h):
    s=os.path.basename(h); J=json.load(open(h+"/sitios.json")); L,a,b=J["shape"]; y,x=J["y0"],J["x0"]
    g=glob.glob(f"work/r44_train/sv/{J['obj']}/{J['seg']}*/sv.zarr"); assert len(g)==1,(s,g)
    o=np.asarray(zarr.open(g[0],mode="r")["0"][:,y:y+a,x:x+b]); v=np.asarray(zarr.open(h+"/sv.zarr",mode="r")["0"][:]); assert o.shape==v.shape,s
    d=f"{T}/{s}/sv.zarr"; os.makedirs(d+"/0"); [shutil.copy(f"{h}/sv.zarr/{m}",f"{d}/{m}") for m in (".zgroup",".zattrs","0/.zarray","0/.zattrs") if os.path.exists(f"{h}/sv.zarr/{m}")]
    w=zarr.open(d,mode="r+")["0"]; w[:]=o; assert np.array_equal(np.asarray(w[:]),o)
    c=np.zeros((a,b),bool)
    for q in J["sitios"]: c[q["cy"]-y,q["cx"]-x]=1
    dif=(o!=v).any(0); return s,float(dif.mean()),int((dif&~ndi.binary_dilation(c,iterations=54,structure=np.ones((3,3)))).sum())
if __name__=="__main__":
    with ProcessPoolExecutor(6) as ex: r=list(ex.map(f,sorted(glob.glob(H+"/*"))))
    print(len(r),"changed fraction by the voids: mean",np.mean([q[1] for q in r]),"pixels changed away from the sites:",sum(q[2] for q in r))
    for a,b in (("A1","A0"),("A1s2","A0s2")):
        c=json.load(open(f"{R}/configs/{a}.json"))
        for d in c["datasets"]:
            if d["sampling_scroll"]=="HN": d["surface_volume_paths"]={s:f"{T}/{s}/sv.zarr" for s in d["segments"]}; assert all(os.path.exists(p) for p in d["surface_volume_paths"].values())
        c["out_dir"]=f"{R}/{b}"; c["description"]=f"r44 {b}: control, identical to {a} but the 72 void crops are replaced by the same crops without voids"
        json.dump(c,open(f"{R}/configs/{b}.json.new","w"),indent=1); os.replace(f"{R}/configs/{b}.json.new",f"{R}/configs/{b}.json")
        x=json.load(open(f"{R}/configs/{a}.json")); print(b,"differs from",a,"in",[k for k in c if c[k]!=x[k]],"datasets",[i["sampling_scroll"] for i,j in zip(c["datasets"],x["datasets"]) if i!=j])
