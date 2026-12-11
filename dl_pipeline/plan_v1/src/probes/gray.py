import sys, json; sys.path.insert(0, "src")
import pandas as pd, numpy as np, cv2, common as C
from shapely.geometry import Polygon
pal = json.load(open("cache/ir_palette_info.json")); iscol = lambda k: bool((pal.get(k) or {}).get("pseudo"))
sub = json.load(open("submissions/sub_v1_probeB_ircolor_obb.json"))
c = pd.read_parquet("test_preds/candidates.parquet"); p = pd.read_parquet("test_preds/crop_cls_probs.parquet"); p = p[p.source == "cand"]
v2c = [x for x in p.columns if x.startswith("v2_")]
m = c.merge(p[["key", "cand_id", "p_anom"] + v2c], on=["key", "cand_id"])
g = m[(m["mod"] == "IR") & ~m.key.map(iscol)].copy()
def in_sub(r):
    q = Polygon(C.poly_from_json(r.poly))
    return any(o["label"] == "hotspot" and Polygon(o["points"]).intersection(q).area > 0.5 * q.area for o in sub[r.key])
g["emitted"] = [in_sub(r) for r in g.itertuples()]
g["rank"] = g.groupby("key").v2_zknn.rank(ascending=False)
print("gray IR imgs", g.key.nunique(), "cands", len(g), "emitted hotspots", g.emitted.sum())
for zt in (4, 6, 8, 12):
    s = g[(g.v2_zknn >= zt) & (g["rank"] <= 2) & ~g.emitted]
    print(f" not-emitted with zknn>={zt} & rank<=2: {len(s)} in {s.key.nunique()} imgs; dself median {s.v2_dself.median():.1f}")
s = g[(g.v2_zknn >= 6) & (g["rank"] <= 2) & ~g.emitted].sort_values("v2_zknn", ascending=False).drop_duplicates("key")
tiles = []
for r in s.head(24).itertuples():
    img = cv2.imread(str(C.raw_path("test", "IR", r.stem))); q = C.poly_from_json(r.poly)
    x0, y0 = q.min(0); x1, y1 = q.max(0); pad = 1.5 * max(x1 - x0, y1 - y0) + 6
    X0, Y0, X1, Y1 = int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(640, x1 + pad)), int(min(512, y1 + pad))
    cv2.polylines(img, [q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
    cr = img[Y0:Y1, X0:X1]; sc = 200 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    t = np.zeros((228, 200, 3), np.uint8); t[:cr.shape[0], :cr.shape[1]] = cr
    cv2.putText(t, f"{r.stem[-3:]} z{r.v2_zknn:.0f} d{r.v2_dself:.0f} c{r.p_anom:.2f}", (2, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1); tiles.append(t)
while len(tiles) % 6: tiles.append(np.zeros((228, 200, 3), np.uint8))
cv2.imwrite("/tmp/aicup_audit/gray_v2.jpg", np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
