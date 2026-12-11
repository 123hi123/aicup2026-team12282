import sys, json; sys.path.insert(0, "src")
import pandas as pd, numpy as np, common as C
from shapely.geometry import Polygon
pal = json.load(open("cache/ir_palette_info.json")); iscol = lambda k: bool((pal.get(k) or {}).get("pseudo"))
base = json.load(open("submissions/sub_v0_official_baseline.json"))
c = pd.read_parquet("test_preds/candidates.parquet"); p = pd.read_parquet("test_preds/crop_cls_probs.parquet")
m = c.merge(p[p.source == "cand"][["key", "cand_id", "p_anom"]], on=["key", "cand_id"], how="left").fillna({"p_anom": 0})
ir = m[m["mod"] == "IR"].copy(); ir["col"] = ir.key.map(iscol)
bh = {k: [Polygon(o["points"]) for o in v if o["label"] == "hotspot"] for k, v in base.items() if "/IR/" in k}
print("baseline hotspots:", sum(map(len, bh.values())), "on colour imgs:", sum(len(v) for k, v in bh.items() if iscol(k)))
def agree(r):
    q = Polygon(C.poly_from_json(r.poly))
    return any(q.intersection(b).area / q.union(b).area >= 0.5 for b in bh.get(r.key, []))
ir["base_hot"] = [agree(r) for r in ir.itertuples()]
for name, s in [("OBB>=0.5", ir.f_anom_obb >= 0.5), ("OBB>=0.7", ir.f_anom_obb >= 0.7), ("seg>=0.3", ir.f_anom_seg >= 0.3), ("cls>=0.5", ir.p_anom >= 0.5)]:
    for col in (False, True):
        d = ir[s & (ir.col == col)]
        print(f"{name:9s} colour={col!s:5s} n={len(d):4d}  agree_with_baseline={d.base_hot.mean() if len(d) else 0:.2f}")
print("baseline hotspots matched by OBB>=0.5:", ir[(ir.f_anom_obb >= 0.5) & ir.base_hot].shape[0], "/ by cls>=0.5:", ir[(ir.p_anom >= 0.5) & ir.base_hot].shape[0])
