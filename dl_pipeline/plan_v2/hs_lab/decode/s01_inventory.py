# -*- coding: utf-8 -*-
"""s01: inventory of every submission file we can find.

For every file: number of images, objects, labels per modality/domain, hash of
the box geometry (to see which files share identical boxes / order), and the
hotspot count split colour (pseudo-colour IR) vs gray IR.

Read-only on everything outside the decode workspace.  CPU only.
"""
import hashlib
import json
import os
import sys
from collections import Counter

import pandas as pd

HOME = os.path.expanduser("~")
WS = f"{HOME}/aicup/plan_v2/hs_lab/decode"
FILES = {}
for d, tag in ((f"{WS}/subs/v2", "v2"), (f"{WS}/subs/v1", "v1")):
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".json"):
            FILES[fn[:-5]] = os.path.join(d, fn)
FILES["sub_v0_official_baseline"] = f"{HOME}/aicup/plan_v1/submissions/sub_v0_official_baseline.json"

feats = pd.read_parquet(f"{HOME}/aicup/plan_v2/cache/v20/feats_test_official.parquet")
COLOR_KEYS = set(feats["key"].unique())
print("colour keys", len(COLOR_KEYS), list(sorted(COLOR_KEYS))[:3])


def geom_hash(sub, keys):
    h = hashlib.sha256()
    for k in keys:
        for o in sub.get(k, []):
            h.update(json.dumps(o["points"]).encode())
        h.update(b"|")
    return h.hexdigest()[:10]


rows = []
subs = {}
for name, path in FILES.items():
    sub = json.load(open(path))
    subs[name] = sub
    keys = sorted(sub)
    ir = [k for k in keys if "/IR/" in k]
    eo = [k for k in keys if "/EO/" in k]
    c = Counter()
    for k in keys:
        mod = "IR" if "/IR/" in k else "EO"
        dom = ("col" if k in COLOR_KEYS else "gray") if mod == "IR" else "eo"
        for o in sub[k]:
            c[(dom, o["label"])] += 1
    rows.append(dict(
        name=name, n_img=len(keys), n_obj=sum(len(v) for v in sub.values()),
        hs_col=c[("col", "hotspot")], hs_gray=c[("gray", "hotspot")], hs_eo=c[("eo", "hotspot")],
        pan_col=c[("col", "solar_panel")], pan_gray=c[("gray", "solar_panel")], pan_eo=c[("eo", "solar_panel")],
        crack_eo=c[("eo", "crack")], crack_ir=c[("col", "crack")] + c[("gray", "crack")],
        gh_ir=geom_hash(sub, ir), gh_eo=geom_hash(sub, eo),
        gh_col=geom_hash(sub, [k for k in ir if k in COLOR_KEYS]),
        gh_gray=geom_hash(sub, [k for k in ir if k not in COLOR_KEYS]),
    ))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
print(df.to_string(index=False))
df.to_csv(f"{WS}/s01_inventory.csv", index=False)
