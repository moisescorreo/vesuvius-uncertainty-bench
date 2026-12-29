"""Check added 2026-12-29 after the results: PHerc0841 void tests drew templates from PHerc1203 bands A, B and C; r44 trained on band A templates.
Repeats A1 - A0 (void minus patch) at 80 % / 87.5 % of ink only with sites whose template is from bands B or C, per face, and lists band A apart."""
import json,numpy as np
R="work/r40_studio/"; sh=lambda x: np.bincount(x,minlength=256)[::-1].cumsum()[::-1]/x.size
def run(sets,name):
    V={}; B={0:[],2:[]}; st=[]
    for j,(K,fs) in enumerate(sets):
        e=np.load(R+f"datos/{K}/etiquetas.npz"); z=(np.load(R+f"datos/{K}/valid.npy")>0)&(e["sup"]>0)&(e["ink"]>127); done=False
        for f in fs:
            q=np.load(R+f"res/{K}/{f}.npz"); C=json.loads(str(q["conds"])); G=json.loads(str(q["regs"])); n=int(q["sitio"].max())+1; l=q["lector"].astype(str); cov={c["sitio"]:c for c in json.loads(str(q["cov"]))}
            if not done:
                for k,F in ((0,"R"),(2,"V")): B[k]+= [cov[s][f"don_{F}F"][0] for s in range(n)]
                st+=[j]*n; done=True
            for m in ("r44-A1","r44-A0","r44-A1s2","r44-A0s2"):
                w=l==m
                if not w.any(): continue
                T=np.zeros((len(C)+1,3,n,max(G.values())+1,64)); T[q["cond"][w],q["cfg"][w],q["sitio"][w],q["region"][w]]=q["hist"][w]; I=sh(np.load(R+f"res/{K}/{m}_a.npy")[z])
                for r in (.8,.875):
                    b=round(int(np.nonzero(I>=r)[0].max())/4); g=lambda c,k:(lambda h:np.where(h.sum(-1)>0,h[:,b:].sum(-1)/np.maximum(h.sum(-1),1),np.nan))(T[C[c],k,:,G["FF"]])
                    for k in (0,2): V.setdefault((m,r,k),[]).append(g("hF",k)-g("pF",k))
    V={k:np.concatenate(v) for k,v in V.items()}; st=np.array(st); rng=np.random.default_rng(42)
    for r in (.8,.875):
        for band,ok in (("B+C","BC"),("A","A")):
            for k,face in ((0,"recto"),(2,"verso")):
                s=np.isin(B[k],list(ok)); idx=np.hstack([rng.choice(np.nonzero(s&(st==j))[0],(10000,(s&(st==j)).sum())) for j in sorted(set(st))])
                print(f"{name} {100*r:g}% bands {band} {face} n {s.sum()}: "+" ; ".join("%s A1 %+.3f A0 %+.3f diff %+.3f [%+.3f, %+.3f]"%(l_,np.nanmean(V[a,r,k][s]),np.nanmean(V[b,r,k][s]),np.nanmean((V[a,r,k]-V[b,r,k])[s]),*np.nanpercentile(np.nanmean((V[a,r,k]-V[b,r,k])[idx],1),[2.5,97.5])) for l_,a,b in (("s42","r44-A1","r44-A0"),("s43","r44-A1s2","r44-A0s2"))))
run([("0841_w00",("iny_ar1","iny_ar2"))],"47 sites"); run([("0841_022814",("iny_conf",)),("0841_214732",("iny_conf",))],"92 sites")
