"""Before/after figures at the void sites chosen by the frozen rule (protocol/2026-12-29_figure_rule.md). Usage: figures.py CSV EX_DIR OUT_DIR"""
import sys,csv,json,numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C,X,O=sys.argv[1:4]; M=[("argus-v3","Argus V3"),("r44-A0","A0 (control)"),("r44-A1","A1 (voids)")]; out={}
rows=[r for r in csv.DictReader(open(C)) if float(r["ink_found_pct"])==80]
for scroll,key in (("PHerc0009B","0009B_125754"),("PHerc0841","0841_w00")):
    v={(r["reader"],r["contrast"],int(r["site"])):r for r in rows if r["scroll"]==scroll and r["contrast"].startswith("own_void")}
    n=1+max(k[2] for k in v); f=lambda m,s,k="difference":[float(v[m,f"own_void_{c}",s][k]) for c in ("recto","verso")]
    sc=np.array([np.mean(f("r44-A1",s)) for s in range(n)]); o=[int(i) for i in np.argsort(sc,kind="stable") if np.isfinite(sc[i])]; Z=np.load(f"{X}/{key}.npz")
    for name,s in (("median",o[(len(o)-1)//2]),("worst",o[-1])):
        t={m:int(v[m,"own_void_recto",s]["threshold"]) for m,_ in M}
        fig,ax=plt.subplots(4,6,figsize=(12,8.6),layout="constrained"); cond=("base","pown","hown"); tit=("untouched","papyrus patch","void")
        for j,(face,cfg,side) in enumerate((("R","a","recto"),("V","c","verso"))):
            F=Z[f"s{s}_{face}_huellaown"]
            for i,cd in enumerate(cond):
                a=ax[0,3*j+i]; k=f"s{s}_{face}_ct_{cd}"
                if k in Z: a.imshow(Z[k],cmap="gray",vmin=0,vmax=255); a.contour(F,[.5],colors="#e69f00",linewidths=.8)
                else: a.text(.5,.5,"CT not saved",ha="center",va="center",transform=a.transAxes,fontsize=8)
                a.set_title(f"{side}: {tit[i]}",fontsize=9)
                for r,(m,lab) in enumerate(M,1):
                    a=ax[r,3*j+i]; mp=Z[f"s{s}_{face}_{cfg}_{m}_{cd}"]; a.imshow(mp,cmap="gray",vmin=0,vmax=255); a.contour(F,[.5],colors="#e69f00",linewidths=.8)
                    if (mp>=t[m]).any() and not (mp>=t[m]).all(): a.contour(mp>=t[m],[.5],colors="#56b4e9",linewidths=.8)
                    a.set_xlabel(f"marked in outline {100*(mp[F]>=t[m]).mean():.0f} %",fontsize=8)
                    if i==0 and j==0: a.set_ylabel(lab,fontsize=9)
        for a in ax.flat: a.set_xticks([]); a.set_yticks([])
        ax[0,0].set_ylabel("CT, 1 layer in front of the face",fontsize=8)
        fig.suptitle(f"{scroll}, {name} site by A1's own-void response (site {s}, score {sc[s]:+.3f}). Orange: pasted outline. Blue: read as ink (80 % of labelled ink found).",fontsize=10)
        fn=f"voids_{scroll}_{name}.png"; fig.savefig(f"{O}/{fn}",dpi=130); plt.close(fig)
        out[fn]=dict(scroll=scroll,rule=name,site=s,score=round(float(sc[s]),4),n_sites=len(o),responses={lab:dict(zip(("recto","verso"),f(m,s))) for m,lab in M}); print(fn,out[fn])
json.dump(out,open(O+"/figures.json","w"),indent=1)
