"""Per-site values and summaries at equal ink (80 % and 87.5 % of labelled ink found; threshold fitted per reader) -> site_values.csv, summary.json.
Sites: PHerc0009B 38 (segment 20250919125754) and PHerc0841 47 (20260220213127). Response = share of marked pixels at or above the threshold."""
import sys, json, csv, numpy as np
sys.dont_write_bytecode=True; O=sys.argv[1]; W="work/"; H=W+"r44_eval/herc/cache/r44_train"; sys.path.insert(0,H+"/scripts")
import r44_metricas as M
sh=lambda x: np.bincount(x,minlength=256)[::-1].cumsum()[::-1]/x.size
P={"void_recto":("a","hF","pF","FF"),"void_verso":("c","hF","pF","FF"),"own_void_recto":("a","hown","pown","Fown"),"own_void_verso":("c","hown","pown","Fown"),"ink":("a","tinta","base","Ftinta"),"ink_patch":("a","ptinta","base","Ftinta")}
D={}                                                   # (scroll, reader) -> (map, ink, blank, value(cfg,region,cond)->(n,bins), sites, bin width)
v,ink,sup=M._etq(); z=v&sup
for m in ["argus-v3","reader-v3","v5","studio","r44-A0","r44-A1","r44-A0s2","r44-A1s2"]:
    q=np.load(H+f"/eval/completa/{m}/iny.npz"); h,k=q["sit_H"],json.loads(str(q["sit_claves"])); mp=np.load(H+f"/eval/completa/{m}/region.npz")["a_mapa"]
    D["PHerc0009B",m]=(mp,z&ink,z&~ink,lambda c,g,r,h=h,k=k: h[:,k.index({"a":"Ra","c":"Vc"}[c]+f"|{r}|{g}")].astype(float),1)
R=W+"r40_studio/"; K="0841_w00"; e=np.load(R+f"datos/{K}/etiquetas.npz"); i=e["ink"]>127; z=(np.load(R+f"datos/{K}/valid.npy")>0)&(e["sup"]>0)
for f in ("iny_ar1","iny_ar2"):
    q=np.load(R+f"res/{K}/{f}.npz"); C=json.loads(str(q["conds"])); G=json.loads(str(q["regs"])); A=q["cond"],q["cfg"],q["sitio"],q["region"],q["lector"]; HH=q["hist"]; n=int(q["sitio"].max())+1
    for m in dict.fromkeys(q["lector"].tolist()):
        T=np.zeros((len(C)+1,3,n,max(G.values())+1,64)); w=A[4]==m; assert HH.shape[1]==64; T[A[0][w],A[1][w],A[2][w],A[3][w]]=HH[w]
        D["PHerc0841",m]=(np.load(R+f"res/{K}/{m}_a.npy"),z&i,z&~i,lambda c,g,r,T=T,C=C,G=G: T[C[r],{"a":0,"c":2}[c],:,G[g]],4)
S={}; rows=[]; rng=np.random.default_rng(42)
idx={s:rng.integers(0,n,(10000,n)) for s,n in (("PHerc0009B",38),("PHerc0841",47))}
def ci(s,x): return dict(mean=round(float(np.nanmean(x)),4),ci95=[round(float(a),4) for a in np.nanpercentile(np.nanmean(x[idx[s]],1),[2.5,97.5])])
for r in (.8,.875):
    X={}
    for (s,m),(mp,I,N,f,bw) in D.items():
        a,b=mp[I],mp[N]; t=int(np.nonzero(sh(a)>=r)[0].max()); j=t if bw==1 else round(t/4); hi,hn=(np.bincount(x,minlength=256) for x in (a,b))
        def val(c,g,cond):
            h=f(c,g,cond); q=h.sum(-1); return np.where(q>0,h[:,j:].sum(-1)/np.maximum(q,1),np.nan)
        x={p:(val(c,G,u),val(c,G,w)) for p,(c,u,w,G) in P.items()}; X[s,m]={p:u-w for p,(u,w) in x.items()}
        S[f"{s}|{m}|ink{100*r:g}"]=dict(threshold=t,false_ink_on_blank_pct=round(100*float(sh(b)[t]),3),auc=round(float(((hn.cumsum()-hn/2)*hi).sum()/hi.sum()/hn.sum()),4),**{p:ci(s,d) for p,d in X[s,m].items()})
        for p,(u,w) in x.items():
            rows+=[(s,m,100*r,t,k,p,round(float(a),4),round(float(b),4),round(float(a-b),4)) for k,(a,b) in enumerate(zip(u,w))]
    for a,b in (("r44-A1","r44-A0"),("r44-A1s2","r44-A0s2"),("r44-A1","v5"),("r44-A1s2","v5"),("r44-A1","argus-v3"),("r44-A1s2","argus-v3")):
        for s in idx:
            if (s,a) in X and (s,b) in X: S[f"{s}|{a} minus {b}|ink{100*r:g}"]={p:ci(s,X[s,a][p]-X[s,b][p]) for p in P}
w=csv.writer(open(O+"/site_values.csv","w",newline="")); w.writerow("scroll reader ink_found_pct threshold site contrast response control difference".split()); w.writerows(rows)
json.dump(S,open(O+"/summary.json","w"),indent=1)
for k,v in S.items():
    if "ink80" in k: print(k,v.get("threshold",""),v.get("false_ink_on_blank_pct",""),v.get("auc",""),{p:v[p]["mean"] for p in P})
