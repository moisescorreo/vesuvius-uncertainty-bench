import json,os
R="work/r44_runs_v2"; T="work/r44_datos_v2"; os.makedirs(R+"/configs",exist_ok=True); os.makedirs(R+"/logs",exist_ok=True)
for base,nom,seed in (("A1","A1",42),("A0","A0",42),("A1","A1s2",43),("A0","A0s2",43),("B1","B1",42)):
    c=json.load(open(f"work/r44_runs/configs/{base}.json"))
    n=0
    for d in c["datasets"]:
        if d["sampling_scroll"]=="HN": d["segments_path"]=T+"/hn/segs"; d["surface_volume_paths"]={s:f"work/r44_train/hn/train/segs/{s}/sv.zarr" for s in d["segments"]}
        else: d["segments_path"]=f"{T}/labels/{d['sampling_scroll']}"
        for s in d["segments"]:
            n+=1; assert os.path.exists(d["surface_volume_paths"][s]),s
            for t in ("inklabels","supervision_mask"): assert os.path.exists(f"{d['segments_path']}/{s}/{s}_{t}.zarr/0/.zarray"),s
    c.update(seed=seed,save_every=1500,out_dir=f"{R}/{nom}",description=c["description"]+f" | v2 corrected labels, seed {seed}"); c["fixed_scroll_prior"]["seed"]=seed
    json.dump(c,open(f"{R}/configs/{nom}.json","w"),indent=1); print(nom,seed,n,c["batch_size"],c["fixed_scroll_prior"]["target_batch_counts"],c["checkpoint"],c["patch_size"])
