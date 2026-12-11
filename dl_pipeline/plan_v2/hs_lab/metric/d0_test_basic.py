# -*- coding: utf-8 -*-
"""Basic facts about the TEST IR images and the boxes of the FINAL file: image sizes, pseudo-colour flag (v20 rule:
mean(max(B,G,R) - min(B,G,R)) > 2.0), module sizes, hotspot sizes per domain.  CPU only, read-only.
Output: d0_test_basic.json, d0_test_images.csv"""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(3)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlib as M  # noqa: E402

FINAL = os.path.join(M.PLAN2, "submissions", "sub_v2_crack12_tmhot.json")
sub = json.load(open(FINAL, encoding="utf-8"))
rows, orow = [], []
for key in sorted(k for k in sub if "/IR/" in k):
    img = cv2.imread(os.path.join(M.DATA, key), cv2.IMREAD_COLOR)
    px = img.astype(np.int16)
    chroma = float((px.max(axis=2) - px.min(axis=2)).mean())
    mx = img.max(axis=2)
    rows.append({"key": key, "h": img.shape[0], "w": img.shape[1], "chroma": chroma, "color": chroma > 2.0,
                 "nonblack14": float((mx > 14).mean()), "n_obj": len(sub[key]),
                 "n_hot": sum(o["label"] == "hotspot" for o in sub[key])})
    for i, o in enumerate(sub[key]):
        g = M.geom(o["points"])
        if g is None:
            continue
        mrr = g.minimum_rotated_rectangle
        xs, ys = mrr.exterior.coords.xy
        e = sorted(np.hypot(xs[j + 1] - xs[j], ys[j + 1] - ys[j]) for j in range(2))
        orow.append((key, i, o["label"], chroma > 2.0, g.area, e[0], e[1], len(o["points"])))
im = pd.DataFrame(rows)
ob = pd.DataFrame(orow, columns=["key", "obj", "label", "color", "area", "short", "long", "n_pts"])
im.to_csv(os.path.join(M.WS, "d0_test_images.csv"), index=False)
ob.to_parquet(os.path.join(M.WS, "d0_test_ir_objs.parquet"))
print("IR images:", len(im), " colour:", int(im.color.sum()), " gray:", int((~im.color).sum()))
print("image sizes:", im.groupby(["color", "w", "h"]).size().to_dict())
print("objects per image (median) colour/gray:", im.groupby("color").n_obj.median().to_dict())
print("non-black share (max>14) colour/gray:", im.groupby("color").nonblack14.mean().round(4).to_dict())
print("vertex counts:", ob.n_pts.value_counts().to_dict())
Q = [.05, .25, .5, .75, .95]
for (col, lab), s in ob.groupby(["color", "label"]):
    print(f"  color={col} label={lab:11s} n={len(s):6d} sqrt(area) q={np.round(np.sqrt(s.area).quantile(Q).values, 1).tolist()}"
          f" short q={np.round(s.short.quantile(Q).values, 1).tolist()} long q={np.round(s.long.quantile(Q).values, 1).tolist()}")
out = {"n_color": int(im.color.sum()), "n_gray": int((~im.color).sum()),
       "sizes": {str(k): int(v) for k, v in im.groupby(["color", "w", "h"]).size().items()},
       "hot_side_q": {f"{c}/{l}": [float(x) for x in np.sqrt(s.area).quantile(Q).values]
                      for (c, l), s in ob.groupby(["color", "label"])}}
json.dump(out, open(os.path.join(M.WS, "d0_test_basic.json"), "w"), indent=1)
