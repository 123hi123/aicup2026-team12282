"""Parametric LB probe builder (all rules automatic, applied to fixed V1 model outputs).

base = sub_v1_primary; then
  (B) pseudo-colour IR: candidates with fold-avg OBB hotspot conf >= --color-thr  -> hotspot (relabel the primary panel, IoU>=0.5)
  (C) gray IR: candidates with v2_zknn >= 8 and in-image zknn rank <= 2         -> hotspot (same relabel)
  (T) optional text-only change: gray-IR hotspots whose paired EO image has a crack get the MBR sentence over {hotspot_0, hotspot_3}
usage: python src/probes/probeD.py --color-thr 0.7 --out sub_v1_probeD1_color_obb07.json [--text-pairedcrack]
"""
import argparse, sys, json, hashlib; sys.path.insert(0, "src")
import pandas as pd, numpy as np, common as C, reasonbank as RB
from shapely.geometry import Polygon

ap = argparse.ArgumentParser()
ap.add_argument("--color-thr", type=float, default=0.5)
ap.add_argument("--gray-z", type=float, default=8.0)
ap.add_argument("--gray-rank", type=int, default=2)
ap.add_argument("--text-pairedcrack", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()

pal = json.load(open("cache/ir_palette_info.json")); iscol = lambda k: bool((pal.get(k) or {}).get("pseudo"))
sub = json.load(open("submissions/sub_v1_primary.json"))
c = pd.read_parquet("test_preds/candidates.parquet"); p = pd.read_parquet("test_preds/crop_cls_probs.parquet"); p = p[p.source == "cand"]
m = c.merge(p[["key", "cand_id", "v2_zknn"]], on=["key", "cand_id"])
m = m[m["mod"] == "IR"].copy(); m["col"] = m.key.map(iscol)
m["zrank"] = m.groupby("key").v2_zknn.rank(ascending=False)
rm = pd.read_parquet("test_preds/reason_mbr.parquet"); rm = {(r.key, r.cand_id): r.reason for r in rm.itertuples() if r.source == "cand"}
hc = RB.clusters_for("hotspot"); hedge = RB.mbr_select({k: 1.0 / len(hc) for k in hc}, "hotspot")[0]

def relabel(rows):
    n = 0
    for r in rows.itertuples():
        q = Polygon(C.poly_from_json(r.poly)); objs = sub[r.key]
        if any(o["label"] == "hotspot" and Polygon(o["points"]).intersection(q).area > 0.5 * q.area for o in objs): continue
        best, bi = 0.0, -1
        for i, o in enumerate(objs):
            if o["label"] != "solar_panel": continue
            P = Polygon(o["points"]); it = P.intersection(q).area; iou = it / (P.area + q.area - it)
            if iou > best: best, bi = iou, i
        if bi >= 0 and best >= 0.5:
            objs[bi] = {"label": "hotspot", "points": objs[bi]["points"], "reason": rm.get((r.key, r.cand_id), hedge)}; n += 1
    return n

nB = relabel(m[m.col & (m.f_anom_obb >= a.color_thr)])
nC = relabel(m[~m.col & (m.v2_zknn >= a.gray_z) & (m.zrank <= a.gray_rank)])
nT = 0
if a.text_pairedcrack:
    pr = RB.prior("hotspot"); sent = RB.mbr_select({"hotspot_0": pr["hotspot_0"], "hotspot_3": pr["hotspot_3"]}, "hotspot")[0]
    for k, objs in sub.items():
        if "/IR/" not in k or iscol(k): continue
        if not any(o["label"] == "crack" for o in sub.get(k.replace("/IR/", "/EO/"), [])): continue
        for o in objs:
            if o["label"] == "hotspot" and o.get("reason") != sent: o["reason"] = sent; nT += 1
cnt = {}
for objs in sub.values():
    for o in objs: cnt[o["label"]] = cnt.get(o["label"], 0) + 1
out = f"submissions/{a.out}"
with open(out, "w", encoding="utf-8") as f: json.dump(sub, f, ensure_ascii=False, allow_nan=False)
print(f"{a.out}: +colour {nB} | +gray {nC} | text-swapped {nT} | counts {cnt} | sha {hashlib.sha256(open(out,'rb').read()).hexdigest()[:16]}")
