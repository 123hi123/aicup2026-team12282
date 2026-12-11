"""Probe B: primary, but on IR pseudo-colour images every candidate with fold-avg OBB hotspot conf >= 0.5 becomes hotspot.
EO and gray IR are left exactly as in primary, so the LB TIoU_hotspot delta isolates the pseudo-colour decision."""
import sys, json, hashlib; sys.path.insert(0, "src")
import pandas as pd, numpy as np, common as C, reasonbank as RB
from shapely.geometry import Polygon
pal = json.load(open("cache/ir_palette_info.json")); iscol = lambda k: bool((pal.get(k) or {}).get("pseudo"))
sub = json.load(open("submissions/sub_v1_primary.json"))
c = pd.read_parquet("test_preds/candidates.parquet")
rm = pd.read_parquet("test_preds/reason_mbr.parquet"); rm = {(r.key, r.cand_id): r.reason for r in rm.itertuples() if r.source == "cand"}
cids = RB.clusters_for("hotspot"); hedge = RB.mbr_select({k: 1.0 / len(cids) for k in cids}, "hotspot")[0]
sel = c[(c["mod"] == "IR") & (c.f_anom_obb >= 0.5) & c.key.map(iscol)]
n = 0
for r in sel.itertuples():
    q = Polygon(C.poly_from_json(r.poly)); objs = sub[r.key]
    if any(o["label"] == "hotspot" and Polygon(o["points"]).intersection(q).area > 0.5 * q.area for o in objs): continue
    best, bi = 0.0, -1
    for i, o in enumerate(objs):
        if o["label"] != "solar_panel": continue
        P = Polygon(o["points"]); it = P.intersection(q).area; iou = it / (P.area + q.area - it)
        if iou > best: best, bi = iou, i
    if bi >= 0 and best >= 0.5:
        objs[bi] = {"label": "hotspot", "points": objs[bi]["points"], "reason": rm.get((r.key, r.cand_id), hedge)}; n += 1
cnt = {}
for objs in sub.values():
    for o in objs: cnt[o["label"]] = cnt.get(o["label"], 0) + 1
print("added hotspots on pseudo-colour IR:", n, "| counts:", cnt, "| hedge:", hedge)
out = "submissions/sub_v1_probeB_ircolor_obb.json"
with open(out, "w", encoding="utf-8") as f: json.dump(sub, f, ensure_ascii=False, allow_nan=False)
print(hashlib.sha256(open(out, "rb").read()).hexdigest())
