"""Per-site values of the r45 confirmation (92 sites of PHerc0841) at equal ink -> confirmation_sites.csv. Same definitions as r45_confirma.py."""
import sys,json,csv,numpy as np
R="work/r40_studio/"; sh=lambda x: np.bincount(x,minlength=256)[::-1].cumsum()[::-1]/x.size
P=(("void_recto","hF","pF","FF",0),("void_verso","hF","pF","FF",2),("own_void_recto","hown","pown","Fown",0),("own_void_verso","hown","pown","Fown",2),("ink","tinta","base","Ftinta",0),("ink_patch","ptinta","base","Ftinta",0)); rows=[]
for K,seg in (("0841_022814","20260221022814"),("0841_214732","20260220214732")):
    q=np.load(R+f"res/{K}/iny_conf.npz"); C=json.loads(str(q["conds"])); G=json.loads(str(q["regs"])); n=int(q["sitio"].max())+1; l=q["lector"].astype(str); e=np.load(R+f"datos/{K}/etiquetas.npz"); z=(np.load(R+f"datos/{K}/valid.npy")>0)&(e["sup"]>0)&(e["ink"]>127)
    for m in dict.fromkeys(l.tolist()):
        w=l==m; T=np.zeros((len(C)+1,3,n,max(G.values())+1,64)); T[q["cond"][w],q["cfg"][w],q["sitio"][w],q["region"][w]]=q["hist"][w]; I=sh(np.load(R+f"res/{K}/{m}_a.npy")[z])
        for r in (.8,.875):
            t=int(np.nonzero(I>=r)[0].max()); f=lambda c,g,k:(lambda h:np.where(h.sum(-1)>0,h[:,round(t/4):].sum(-1)/np.maximum(h.sum(-1),1),np.nan))(T[C[c],k,:,G[g]])
            for p,u,v,g,k in P:
                a,b=f(u,g,k),f(v,g,k); rows+=[(seg,m,100*r,t,s,p,round(float(a[s]),4),round(float(b[s]),4),round(float(a[s]-b[s]),4)) for s in range(n)]
w=csv.writer(open(sys.argv[1],"w",newline="")); w.writerow("segment reader ink_found_pct threshold site contrast response control difference".split()); w.writerows(rows)
for m in ("r44-A1","r44-r45","r44-A0b"): print(m,{p[0]:round(float(np.nanmean([x[8] for x in rows if x[1]==m and x[2]==80 and x[5]==p[0]])),4) for p in P})
