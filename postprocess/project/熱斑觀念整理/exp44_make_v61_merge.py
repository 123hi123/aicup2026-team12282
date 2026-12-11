"""實驗 44：合併版 v61 = 隊友 0.854 檔（sub_v2_crack12_tmhot.json，原檔不改）+ 我們 Public 證實過的灰階改動。
只加不刪隊友的熱斑；彩色、裂紋、EO 都不動。
  1. 灰階新增：v59 相對 v46 的 92 個灰階新增熱斑（v59 Public 熱斑 0.4713 的那批），
     用框重疊（多邊形 IoU ≥ 0.5）對到隊友的框；隊友是 solar_panel 才改成 hotspot（補原因句子），已經是熱斑就不動，對不到就跳過（不新增框）。
  2. 刪空框（R3，v59 也有）：隊友的 solar_panel 框內 > 50% 是黑色遮罩 → 刪除（熱斑、裂紋框不動）。
  文字保護：任何改動會讓某一句原因消失就跳過。
另外印出比對：隊友和我們 v59 的熱斑重疊（灰階、彩色分開）。輸出 D:\\project\\submissions\\v61_merge_teammate.json"""
import collections, glob, json, os, sys
import cv2, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"D:\aicup_pv_baseline"); sys.path.insert(0, "tools")
from ir_preprocess_view import is_color, read
TM = r"D:\project\submissions\隊友_0854\sub_v2_crack12_tmhot.json"
tm = json.load(open(TM, encoding="utf-8")); v46 = json.load(open(r"D:\project\submissions\v46.json", encoding="utf-8"))
v59 = json.load(open(r"D:\project\submissions\v59_lit_r45_refl.json", encoding="utf-8")); P = lambda o: json.dumps(o["points"])
def poly(pts):
    p = np.asarray(pts, np.float32)
    if len(p) == 2: p = np.float32([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]])
    return np.round(p).astype(np.int32)
def iou(a, b):
    pa, pb = poly(a), poly(b); x0, y0 = np.minimum(pa.min(0), pb.min(0)); x1, y1 = np.maximum(pa.max(0), pb.max(0))
    ma = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); mb = ma.copy()
    cv2.fillPoly(ma, [pa - [x0, y0]], 1); cv2.fillPoly(mb, [pb - [x0, y0]], 1)
    u = (ma | mb).sum(); return (ma & mb).sum() / u if u else 0.0
colour = {}
def iscol(k):
    if k not in colour: colour[k] = is_color(read(os.path.join("data", *k.split("/"))))
    return colour[k]
# ---- 比對：隊友 vs v59 的熱斑 ----
st = collections.Counter()
for k in tm:
    if "/IR/" not in k: continue
    t = "彩色" if iscol(k) else "灰階"
    th = [o for o in tm[k] if o["label"] == "hotspot"]; oh = [o for o in v59.get(k, []) if o["label"] == "hotspot"]
    st[t + " 隊友熱斑"] += len(th); st[t + " 我們熱斑"] += len(oh)
    st[t + " 兩邊都有"] += sum(any(iou(a["points"], b["points"]) >= 0.5 for b in oh) for a in th)
print("熱斑比對（IoU ≥ 0.5）：", dict(st))
# ---- 1. 灰階新增 ----
out = json.loads(json.dumps(tm)); log = collections.Counter()
reasons_all = collections.Counter(o["reason"] for x in tm.values() for o in x if o.get("reason"))
hot_r = collections.Counter(o["reason"] for x in tm.values() for o in x if o["label"] == "hotspot" and o.get("reason")); glob_r = hot_r.most_common(1)[0][0]
for k, objs in v59.items():
    if "/IR/" not in k or iscol(k): continue
    h46 = {P(o) for o in v46.get(k, []) if o["label"] == "hotspot"}
    for a in [o for o in objs if o["label"] == "hotspot" and P(o) not in h46]:
        log["我們的灰階新增"] += 1
        cand = [(iou(a["points"], b["points"]), i) for i, b in enumerate(out.get(k, []))]
        if not cand or max(cand)[0] < 0.5: log["對不到隊友的框（跳過）"] += 1; continue
        s, i = max(cand); o = out[k][i]
        if o["label"] == "hotspot": log["隊友已經是熱斑"] += 1; continue
        if o["label"] != "solar_panel": log["隊友是其他類別（跳過）"] += 1; continue
        if o.get("reason") and reasons_all[o["reason"]] <= 1: log["文字保護（跳過）"] += 1; continue
        if o.get("reason"): reasons_all[o["reason"]] -= 1
        rs = collections.Counter(x["reason"] for x in tm[k] if x["label"] == "hotspot" and x.get("reason")).most_common(1)
        r = rs[0][0] if rs else glob_r; o2 = dict(o); o2["label"] = "hotspot"; o2["reason"] = r; out[k][i] = o2; reasons_all[r] += 1
        log["改成熱斑"] += 1
# ---- 2. 刪空框 ----
for k, objs in out.items():
    fp = os.path.join("data", *k.split("/"))
    img = cv2.imdecode(np.fromfile(fp, np.uint8), 0) if os.path.exists(fp) else None
    if img is None: log["缺圖（跳過空框）"] += 1; continue
    drop = set()
    for i, o in enumerate(objs):
        if o["label"] != "solar_panel": continue
        m = np.zeros(img.shape, np.uint8); cv2.fillPoly(m, [poly(o["points"])], 1); m = m > 0
        if (float((img[m] <= 20).mean()) if m.any() else 1.0) > 0.5:
            r = o.get("reason")
            if r and reasons_all[r] <= 1: log["空框文字保護（跳過）"] += 1; continue
            if r: reasons_all[r] -= 1
            drop.add(i)
    if drop: out[k] = [o for j, o in enumerate(objs) if j not in drop]; log["刪空框"] += len(drop)
lost = {o.get("reason") for x in tm.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and set(out) == set(tm), lost
json.dump(out, open(r"D:\project\submissions\v61_merge_teammate.json", "w", encoding="utf-8"), ensure_ascii=False)
cnt = lambda d: dict(collections.Counter(o["label"] for x in d.values() for o in x))
print(dict(log)); print("隊友", cnt(tm)); print("v61 ", cnt(out))
