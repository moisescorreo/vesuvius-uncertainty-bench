"""Download 14 small hand-traced squares (57 MB, CC BY-NC 4.0) of vincentl065/herculaneum-ink-labels, revision main.

  python descargar_recortes.py DIR
All of them have role=reference (quality 5) and none comes from a test scroll.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = "datasets/vincentl065/herculaneum-ink-labels"
ENTRIES = """PHerc0500P2/20250919184431-0500P2-wrap04_0919/ec_0_1113394962_1_3
PHerc0139/w050/ec_0_1548608413_12_12
PHerc0139/w052/ec_0_61936858_10_18
PHerc0139/w059/ec_12_250865687_3_14
PHerc0139/w036/ec_1_1205192505_7_0
PHerc0500P2/ec_1_1623935817_6_3/ec_1_1623935817_6_3
PHerc0139/w058/ec_1_1631834483_6_7
PHerc0500P2/20250825181928-2/ec_1_1805603660_5_4
PHerc0139/w041/ec_1_428079942_0_4
PHerc0814/20250926165636-auto_trace_20250926165636789/ec_1_673229567_5_1
PHerc0139/w032/ec_1_751086073_4_1
PHerc0139/w056/ec_1_998391688_1_2
PHerc0814/20260226000000-46527_2um_try2/ec_3_1408356073_3_0
PHerc0009B/20250919064353/ec_6_244034965_4_5""".split()


def get(url):
    for t in range(6):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception as e:
            err = e
            time.sleep(8 * (t + 1))
    raise SystemExit(f"{url}: {err}")


for e in ENTRIES:
    for f in json.loads(get(f"https://huggingface.co/api/{REPO}/tree/main/{e}?recursive=1")):
        n = f["path"]
        if f["type"] != "file" or not ("layers.zarr" in n or n.endswith(("style_A.png", "provenance.json"))):
            continue
        o = Path(sys.argv[1]) / n
        if not o.exists():
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_bytes(get(f"https://huggingface.co/{REPO}/resolve/main/{n}"))
    print(e, flush=True)
