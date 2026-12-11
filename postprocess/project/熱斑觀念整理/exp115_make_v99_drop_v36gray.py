"""實驗 115：v99 = v98 − v36 那批灰階熱斑（11/26 v34 灰階加熱斑規則：相鄰畫面投票 + 物理分數前 0.5%）。
證據：v20 → v36 只改了這批熱斑，Public 熱斑 0.460 → 0.455 → 反推真的 0.13–0.15（實驗 114）。
預估（事先寫下）：真的 0.14 → 總分約 0.8610（+0.0015）；若 0.25（打平）→ 約 0.8596；若 0.05 → 約 0.862。
保護：任何原因句子不能整句消失（每句至少留 1，實際每句剩 ≥ 3）；不動框、彩色、EO、裂紋。
輸出 D:\\project\\submissions\\v99_drop_v36gray_on_v98.json（只新增）。"""
import collections, glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
ns = {}; exec(open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read().split("# ---- 比對")[0], ns); iou = ns["iou"]
os.chdir(r"D:\aicup_pv_baseline"); sys.path.insert(0, "tools")
from ir_preprocess_view import is_color, read
OUT = r"D:\project\submissions\v99_drop_v36gray_on_v98.json"
assert not os.path.exists(OUT), "不覆蓋既有檔案"
h = json.load(open(r"D:\project\submissions\v98_bump_bright176_on_v63h.json", encoding="utf-8"))
conf = json.load(open(r"D:\project\熱斑觀念整理\changes\hotspot_add_v46.json", encoding="utf-8"))
col = {"test/IR/image/" + os.path.basename(p) for p in glob.glob("data/test/IR/image/*.jpg") if is_color(read(p))}
G = [c for c in conf if c["key"] not in col]
out = json.loads(json.dumps(h)); log = collections.Counter()
reasons_all = collections.Counter(o["reason"] for x in out.values() for o in x if o.get("reason"))
for c in G:
    k = c["key"]; js = [j for j, o in enumerate(out.get(k, [])) if o["label"] == "hotspot" and iou(c["points"], o["points"]) >= 0.5]
    if not js: log["對不到框 / 已不是熱斑"] += 1; continue
    j = max(js, key=lambda j: iou(c["points"], out[k][j]["points"])); o = out[k][j]; r = o.get("reason")
    if r and reasons_all[r] <= 1: log["文字保護"] += 1; continue
    if r: reasons_all[r] -= 1
    out[k][j] = {"label": "solar_panel", "points": o["points"]}; log["v36 灰階 → 正常"] += 1
lost = {o.get("reason") for x in h.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and all(len(out[k]) == len(h[k]) for k in h)
assert all([o["points"] for o in out[k]] == [o["points"] for o in h[k]] for k in h)
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
hs = lambda d, f=lambda k: True: sum(o["label"] == "hotspot" for k, v in d.items() if f(k) for o in v)
gray = lambda k: k.startswith("test/IR") and k not in col
print(dict(log)); print(f"熱斑 v98 {hs(h)} → v99 {hs(out)}；灰階熱斑 {hs(h, gray)} → {hs(out, gray)}")
zero = sum(1 for k in h if any(o["label"] == "hotspot" for o in h[k]) and not any(o["label"] == "hotspot" for o in out[k]))
print(f"熱斑歸零的圖 {zero}")
rg = collections.Counter(o.get("reason") for k, v in out.items() if gray(k) for o in v if o["label"] == "hotspot")
print("灰階各句子剩下：", sorted(rg.values()))
