# full map of one segment (argv 1), reading (a), for the threshold of each 17-layer reader
import sys, json, numpy as np
sys.path.insert(0, "work/r40_studio/scripts"); from lector_ar import LectorAr
R="work/r40_studio/"; K=sys.argv[1]; c,s=json.load(open(R+f"res/{K}/preparar.json"))["ventanas"]["a"]
S=np.load(R+f"datos/{K}/pila.npy",mmap_mode="r"); w=np.ascontiguousarray(S[c-8:c+9])
for n in sys.argv[2:]:
    m=LectorAr(n).leer([w])[0]; np.save(R+f"res/{K}/{n}_a.npy",m); print(n,m.shape,m.dtype,m.mean())
