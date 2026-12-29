import numpy as np, json, sys
R="work/r40_studio/res/0841_w00/"; a=np.load(R+sys.argv[1]); b=np.load(R+"iny_ar_nov.npz")
def T(z):
    c={v:k for k,v in json.loads(str(z["conds"])).items()}; g={v:k for k,v in json.loads(str(z["regs"])).items()}
    return {(int(s),int(k),str(l),c[int(x)],g[int(r)]):h.astype(float) for s,k,l,x,r,h in zip(z["sitio"],z["cfg"],z["lector"],z["cond"],z["region"],z["hist"])}
A,B=T(a),T(b); k=[x for x in A if x in B]; print(len(A),len(B),"common",len(k),"readers",sorted({x[2] for x in k}))
print("same pixel counts",all(A[x].sum()==B[x].sum() for x in k),"max share of pixels in another bin",max(np.abs(A[x]-B[x]).sum()/2/max(A[x].sum(),1) for x in k),
 "max diff of share>=128",max(abs(A[x][32:].sum()-B[x][32:].sum())/max(A[x].sum(),1) for x in k))
