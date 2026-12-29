"""CT panels and stored maps for the figure sites, from the same run as the per-site table (own voids only). Writes ex2/<key>.npz."""
import sys,json,csv,numpy as np
from pathlib import Path
W="work/"; sys.dont_write_bytecode=True; sys.path.insert(0,W+"r44_eval/herc/cache/r44_train/scripts"); import r44_iny as I, r44_ev_comun as F
rows=[r for r in csv.DictReader(open("site_values.csv")) if float(r["ink_found_pct"])==80 and r["reader"]=="r44-A1" and r["contrast"].startswith("own_void")]
Path("ex2").mkdir(exist_ok=True)
for key,scroll,root in (("0009B_125754","PHerc0009B",F.R40V),("0841_w00","PHerc0841",Path(W+"r40_studio"))):
    v={}; [v.setdefault(int(r["site"]),[]).append(float(r["difference"])) for r in rows if r["scroll"]==scroll]
    sc=np.array([np.mean(v[s]) for s in range(len(v))]); o=[int(i) for i in np.argsort(sc,kind="stable") if np.isfinite(sc[i])]; out={}
    q=I.Inyector(key,"C",r40v=root); E=np.load(W+"r40_studio/res/0841_w00/ejemplos_figs.npz") if key=="0841_w00" else None
    ex={m:np.load(F.EVAL/"completa"/m/"iny.npz") for m in ("argus-v3","r44-A0","r44-A1")} if E is None else None
    cov=json.loads(str((ex["r44-A1"] if ex else np.load(W+"r40_studio/res/0841_w00/iny_figs.npz"))["cov"])); cov={c["sitio"]:c for c in cov}
    for s in (o[(len(o)-1)//2],o[-1]):
        cy,cx,_=q.sitios[s]; ys,xs=slice(cy-I.CR//2,cy+I.CR//2),slice(cx-I.CR//2,cx+I.CR//2); S=np.asarray(q.S[:,ys,xs]).astype(np.float32); L=q.L
        for f,cfg,k2 in (("R","a","Ra"),("V","c","Vc")):
            sg=I.SENT[f]; jj=np.clip(np.rint((q.fR if f=="R" else q.fV)[ys,xs]+(L-1)/2.0).astype(np.int64),0,L-1); jo=cov[s][f"own_{f}"]
            M,V,B=(q.own[k][jo] for k in ("M","V","Vcuerpo")); fp=I.regiones_de(M.any(0))[0][I.C0,I.C0]; out[f"s{s}_{f}_huellaown"]=fp
            for cd,val in (("base",None),("pown",B),("hown",V)):
                Z=S.copy()
                if val is not None: I.aplicar(Z,jj,sg,M,val.astype(np.float32),range(1,I.K+1))
                out[f"s{s}_{f}_ct_{cd}"]=np.take_along_axis(I.a_u8(Z)[:,I.C0,I.C0],np.clip(jj[I.C0,I.C0]+sg,0,L-1)[None],0)[0]
                for m in ("argus-v3","r44-A0","r44-A1"): out[f"s{s}_{f}_{cfg}_{m}_{cd}"]=ex[m][f"s{s}_{k2}_{cd}"] if ex else E[f"s{s}_{f}_{cfg}_{m}_{cd}"]
            if E is not None: print("  same footprint and CT as the reading run:",np.array_equal(fp,E[f"s{s}_{f}_huellaown"]),[int(abs(out[f"s{s}_{f}_ct_{c}"].astype(int)-E[f"s{s}_{f}_ct_{c}"][2]).max()) for c in ("base","hown")])
            t=int([r for r in rows if r["scroll"]==scroll][0]["threshold"]); g=[float(r["difference"]) for r in rows if r["scroll"]==scroll and int(r["site"])==s and r["contrast"]==("own_void_recto" if f=="R" else "own_void_verso")][0]
            mk=lambda c:(out[f"s{s}_{f}_{cfg}_r44-A1_{c}"][fp]>=t).mean(); print(key,s,f,"table",g,"map",round(float(mk("hown")-mk("pown")),4))
    np.savez_compressed(f"ex2/{key}.npz",**out)
