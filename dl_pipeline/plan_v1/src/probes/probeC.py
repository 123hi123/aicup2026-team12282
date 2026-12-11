"""Probe C = probe B + gray-IR thermal-v2 rescue (v2_zknn >= 8 and in-image rank <= 2) -> isolates the gray-IR decision."""
import sys, json, hashlib; sys.path.insert(0, "src")
import pandas as pd, numpy as np, common as C, reasonbank as RB
from shapely.geometry import Polygon
pal = json.load(open("cache/ir_palette_info.json")); iscol = lambda k: bool((pal.get(k) or {}).get("pseudo"))
sub = json.load(open("submissions/sub_v1_probeB_ircolor_obb.json"))
c = pd.read_parquet("test_preds/candidates.parquet"); p = pd.read_parquet("test_preds/crop_cls_probs.parquet"); p = p[p.source == "cand"]
m = c.merge(p[["key", "cand_id", "v2_zknn"]], on=["key", "cand_id"])
g = m[(m["mod"] == "IR") & ~m.key.map(iscol)].copy(); g["rank"] = g.groupby("key").v2_zknn.rank(ascending=False)
rm = pd.read_parquet("test_preds/reason_mbr.parquet"); rm = {(r.key, r.cand_id): r.reason for r in rm.itertuples() if r.source == "cand"}
cids = RB.clusters_for("hotspot"); hedge = RB.mbr_select({k: 1.0 / len(cids) for k in cids}, "hotspot")[0]
n = 0
for r in g[(g.v2_zknn >= 8) & (g["rank"] <= 2)].itertuples():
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
out = "submissions/sub_v1_probeC_irgray_v2.json"
with open(out, "w", encoding="utf-8") as f: json.dump(sub, f, ensure_ascii=False, allow_nan=False)
print("added gray-IR hotspots:", n, "| counts:", cnt, "|", hashlib.sha256(open(out, "rb").read()).hexdigest()[:16])
