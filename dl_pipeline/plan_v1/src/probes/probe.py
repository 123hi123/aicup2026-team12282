"""Build an LB probe: primary + detector-driven anomalies the classifiers rejected (EO new scenes, IR pseudo-colour)."""
import sys, json, hashlib; sys.path.insert(0, "src")
import pandas as pd, numpy as np, common as C, reasonbank as RB
from shapely.geometry import Polygon
sub = json.load(open("submissions/sub_v1_primary.json"))
bad = sum(1 for objs in sub.values() for o in objs if Polygon(o["points"]).area < 1.0)
print("primary: objects with area<1px:", bad)
pal = json.load(open("cache/ir_palette_info.json"))
c = pd.read_parquet("test_preds/candidates.parquet"); p = pd.read_parquet("test_preds/crop_cls_probs.parquet")
m = c.merge(p[p.source == "cand"][["key", "cand_id", "p_anom"]], on=["key", "cand_id"], how="left").fillna({"p_anom": 0})
sel = m[((m["mod"] == "EO") & (m.f_anom_obb >= 0.5)) |
        ((m["mod"] == "IR") & (m.f_anom_obb >= 0.7) & m.key.map(lambda k: bool((pal.get(k) or {}).get("pseudo"))))]
reason = {"crack": RB.mbr_select(RB.prior("crack"), "crack")[0], "hotspot": RB.mbr_select(RB.prior("hotspot"), "hotspot")[0]}
n = {"crack": 0, "hotspot": 0}
for r in sel.itertuples():
    lab = C.ANOM[r.mod]; q = Polygon(C.poly_from_json(r.poly))
    objs = sub.get(r.key, [])
    if any(o["label"] == lab and Polygon(o["points"]).intersection(q).area / max(q.area, 1e-9) > 0.5 for o in objs):
        continue                                            # already an anomaly in primary
    best, bi = 0.0, -1
    for i, o in enumerate(objs):
        if o["label"] != "solar_panel": continue
        P = Polygon(o["points"]); inter = P.intersection(q).area; iou = inter / (P.area + q.area - inter)
        if iou > best: best, bi = iou, i
    if bi >= 0 and best >= 0.5:
        objs[bi] = {"label": lab, "points": objs[bi]["points"], "reason": reason[lab]}; n[lab] += 1
print("relabelled panel->anomaly:", n, "reasons:", reason)
cnt = {}
for objs in sub.values():
    for o in objs: cnt[o["label"]] = cnt.get(o["label"], 0) + 1
print("probe counts:", cnt)
with open("submissions/sub_v1_probe_detanom.json", "w", encoding="utf-8") as f:
    json.dump(sub, f, ensure_ascii=False, allow_nan=False)
print(hashlib.sha256(open("submissions/sub_v1_probe_detanom.json", "rb").read()).hexdigest())
