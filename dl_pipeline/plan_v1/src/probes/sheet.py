import sys, json; sys.path.insert(0, "src")
import pandas as pd, numpy as np, cv2, common as C
c = pd.read_parquet("test_preds/candidates.parquet")
p = pd.read_parquet("test_preds/crop_cls_probs.parquet"); p = p[p.source == "cand"][["key", "cand_id", "p_anom"]]
m = c.merge(p, on=["key", "cand_id"], how="left").fillna({"p_anom": 0})
def tile(r, size=220):
    sp, mod, stem = C.parse_key(r.key)
    img = cv2.imread(str(C.raw_path(sp, mod, stem)))
    q = C.poly_from_json(r.poly); x0, y0 = q.min(0); x1, y1 = q.max(0)
    w, h = x1 - x0, y1 - y0; pad = 0.6 * max(w, h) + 6
    X0, Y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad)); X1, Y1 = int(min(img.shape[1], x1 + pad)), int(min(img.shape[0], y1 + pad))
    cv2.polylines(img, [q.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
    cr = img[Y0:Y1, X0:X1]; s = size / max(cr.shape[:2]); cr = cv2.resize(cr, None, fx=s, fy=s)
    out = np.zeros((size + 30, size, 3), np.uint8); out[:cr.shape[0], :cr.shape[1]] = cr
    cv2.putText(out, f"{stem[-3:]} obb{r.f_anom_obb:.2f} cls{r.p_anom:.2f}", (2, size + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return out
def sheet(df, name, n=24, cols=6):
    df = df.head(n); ts = [tile(r) for r in df.itertuples()]
    while len(ts) % cols: ts.append(np.zeros_like(ts[0]))
    rows = [np.hstack(ts[i:i + cols]) for i in range(0, len(ts), cols)]
    cv2.imwrite(f"/tmp/aicup_audit/{name}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(name, len(df))
for mod in ("EO", "IR"):
    d = m[m["mod"] == mod]
    det_only = d[(d.f_anom_obb > 0.5) & (d.p_anom < 0.05)].sort_values("f_anom_obb", ascending=False)
    # spread over images: one per image
    det_only = det_only.drop_duplicates("key")
    sheet(det_only, f"{mod}_detYes_clsNo")
    sheet(d[d.p_anom > 0.5].sort_values("p_anom", ascending=False).drop_duplicates("key"), f"{mod}_clsYes")
    print(mod, "det-only images:", d[(d.f_anom_obb > 0.5) & (d.p_anom < 0.05)].key.nunique())
