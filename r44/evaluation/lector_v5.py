import numpy as np, torch
from reader_v5.infer import read_slab
from reader_v5.network import load_reader
class LectorV5:
    """Reader V5 (author's defaults: one pass, 384 px tiles, half overlap) on 21-layer uint8 crops already in reading order; output trunc(p*255)."""
    def __init__(self, batch=4): self.model=load_reader("work/v5/reader-v5.pt","cuda"); self.b=batch
    def leer(self, recortes, congelar=None, devolver_params=False, cfgs=None, conds=None):
        out=[]
        for R in recortes:
            assert R.shape[0]==21,R.shape
            p=np.where(R[10]>0,read_slab(self.model,R,batch_size=self.b,device="cuda")[0],0); out.append((np.clip(p,0,1)*255).astype(np.uint8))
        return (out,[None]*len(out)) if devolver_params else out
