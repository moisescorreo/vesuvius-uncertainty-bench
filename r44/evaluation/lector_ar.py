import sys, types
# ev_torch.py runs main() on import (no __main__ guard) and the queue uses that file: load only its definitions here
_t = open("work/r44_eval/ev_torch.py").read().rstrip().split("\n"); assert _t[-1].strip().endswith("main()"), _t[-1]
ev = types.ModuleType("ev_torch_def"); exec(compile("\n".join(_t[:-1]) + ("\n" if not _t[-1].startswith("if") else ""), "ev_torch_def", "exec"), ev.__dict__)
class LectorAr:
    def __init__(self, nombre): self.L = ev.LectorTorch(nombre)
    def leer(self, recortes, congelar=None, devolver_params=False, cfgs=None, conds=None):
        out = self.L.leer(list(recortes)) if len(recortes) else []
        return (out, [None]*len(out)) if devolver_params else out
