import sys, json; sys.path.insert(0, "src")
import pandas as pd, numpy as np, cv2, common as C, reasonbank as RB
pal = json.load(open("cache/ir_palette_info.json"))
def is_col(stem):
    v = pal.get(f"test/IR/image/{stem}.jpg") or {}
    if isinstance(v, dict): return bool(v.get("is_color", v.get("color", v.get("pseudo", False))))
    return False
k0 = list(pal)[:2]; print("palette keys sample:", k0, str(pal[k0[0]])[:200])
c = pd.read_parquet("test_preds/candidates.parquet"); p = pd.read_parquet("test_preds/crop_cls_probs.parquet")
p = p[p.source == "cand"]
m = c.merge(p[["key", "cand_id", "p_anom"] + [x for x in p.columns if x.startswith("v2_")]], on=["key", "cand_id"], how="left")
ir = m[m["mod"] == "IR"].copy(); ir["color"] = ir.stem.map(is_col)
print("IR test images color:", ir.drop_duplicates("key").color.sum(), "/", ir.key.nunique())
for col, g in ir.groupby("color"):
    print(f" color={col}: imgs {g.key.nunique()} cands {len(g)} | cls>0.5 {(g.p_anom>0.5).sum()} imgs_with_cls {g[g.p_anom>0.5].key.nunique()} | obb>0.5 {(g.f_anom_obb>0.5).sum()} imgs_with_obb {g[g.f_anom_obb>0.5].key.nunique()}"
          + (f" | v2_zknn>8 {(g.v2_zknn>8).sum()}" if "v2_zknn" in g else ""))
for name in ("primary", "conservative", "cliff_safe"):
    s = json.load(open(f"submissions/sub_v1_{name}.json")); n = {True: 0, False: 0}; ni = {True: set(), False: set()}
    for k, objs in s.items():
        if "/IR/" not in k: continue
        stem = k.split("/")[-1][:-4]; col = is_col(stem)
        h = sum(o["label"] == "hotspot" for o in objs); n[col] += h
        if h: ni[col].add(stem)
    print(f" {name}: hotspots on color imgs {n[True]} ({len(ni[True])} imgs) | on gray {n[False]} ({len(ni[False])} imgs)")
# train crack examples per cluster
gt = C.load_gt("EO"); rows = []
for k, objs in gt.items():
    for o in objs:
        if o["label"] == "crack": rows.append((k, o, RB.cause_of_reason(o["reason"], "crack")))
tiles = []
for cl in ("crack_0", "crack_1", "crack_2"):
    sel = [r for r in rows if r[2] == cl]; seen = set(); pick = []
    for r in sel:
        if r[0] not in seen: seen.add(r[0]); pick.append(r)
    for k, o, _ in pick[:6]:
        sp, mod, stem = C.parse_key(k); img = cv2.imread(str(C.raw_path(sp, mod, stem)))
        q = np.asarray(o["points"]); x0, y0 = q.min(0); x1, y1 = q.max(0); pad = 0.5 * max(x1 - x0, y1 - y0)
        X0, Y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad)); X1, Y1 = int(min(1920, x1 + pad)), int(min(1080, y1 + pad))
        cv2.polylines(img, [q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        cr = img[Y0:Y1, X0:X1]; s = 220 / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s, fy=s)
        t = np.zeros((250, 220, 3), np.uint8); t[:cr.shape[0], :cr.shape[1]] = cr
        cv2.putText(t, f"{cl} {stem[-4:]}", (2, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1); tiles.append(t)
    while len(tiles) % 6: tiles.append(np.zeros((250, 220, 3), np.uint8))
cv2.imwrite("/tmp/aicup_audit/train_cracks.jpg", np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
