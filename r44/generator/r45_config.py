import json,os
R="work/r44_runs_v2"; T="work/r45_datos"
for base,nom,sv in (("A1","r45","sv"),("A0","A0b","sv_limpio"),("A1s2","r45s2","sv"),("A0s2","A0bs2","sv_limpio")):
    c=json.load(open(f"{R}/configs/{base}.json"))
    for d in c["datasets"]:
        if d["sampling_scroll"]=="HN":
            d["segments_path"]=T+"/segs"; d["surface_volume_paths"]={s:f"{T}/{sv}/{s}/sv.zarr" for s in d["segments"]}
            for s in d["segments"]:
                assert os.path.exists(d["surface_volume_paths"][s]+"/0/.zarray"),s
                for t in ("inklabels","supervision_mask"): assert os.path.exists(f"{T}/segs/{s}/{s}_{t}.zarr/0/.zarray"),s
    c.update(save_every=3000,out_dir=f"{R}/{nom}",description=f"{nom}: {base} plus 280 pasted-ink cells and 280 ink-free twins, seed {c['seed']}"); json.dump(c,open(f"{R}/configs/{nom}.json","w"),indent=1); print(nom,c["seed"],len(d["segments"]))
