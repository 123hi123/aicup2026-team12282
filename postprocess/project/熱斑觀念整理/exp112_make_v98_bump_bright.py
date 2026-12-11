"""實驗 112：v98 = v63h − 「凸起和亮點都偏低」的彩色熱斑（使用者的規則：凸起 又 亮點 才是熱斑）。
分數（同實驗 111，計算前固定）：AND = 排名(min(凸起排名, 亮點排名))，凸起 = 相位對稱 ZE_O、亮點 = v20 白點 self（p99.5 − 模組中位數），
排名在全部 16,352 片彩色模組上算；門檻 = v63h 彩色熱斑 AND 分數的第 20 百分位；低於門檻、非 Public 證實的 → 改成 solar_panel。
證據：訓練集候選內 AND 0.890（凸起+亮點 94% 真、都沒有 8%）；彩色 Public 5 批留一批誤差 0.169（事先門檻 0.15，差一點沒過 → 使用者決定照樣做測試）。
預估（事先寫下）：AND 預測 0.04，但它沒過門檻，實際估 0.05–0.30 → 總分 0.855–0.863；≥ 0.8580 才可當最終檔，否則最終傳 v63h。
不動：Public 證實熱斑、文字句子、框座標、灰階、EO、裂紋。輸出 D:\\project\\submissions\\v98_bump_bright176_on_v63h.json（只新增）。"""
import collections, json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp108_uniform_left_in_v63h.py", encoding="utf-8").read()
exec(src.split('print(f"均勻門檻')[0])          # h63、A、F68、F20、m2b、n、v63
OUT = r"D:\project\submissions\v98_bump_bright176_on_v63h.json"
assert not os.path.exists(OUT), "不覆蓋既有檔案"
rk = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / (len(v) - 1)
AND = rk(np.minimum(rk(F68["ZE_O"]), rk(F20[:, 0])))
thr = np.quantile(AND[h63], 0.2); sel = h63 & ~A & (AND < thr)
print(f"門檻 {thr:.4f}；選到 {sel.sum()} 個（實驗 111 是 176）")
assert sel.sum() == 176
sys.path.insert(0, r"D:\project\熱斑觀念整理")
ns = {}; exec(open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read().split("# ---- 比對")[0], ns); iou = ns["iou"]
conf = json.load(open(r"D:\project\熱斑觀念整理\changes\hotspot_add_v46.json", encoding="utf-8"))
h = v63; out = json.loads(json.dumps(h)); log = collections.Counter()
reasons_all = collections.Counter(o["reason"] for x in out.values() for o in x if o.get("reason"))
for i in np.where(sel)[0]:
    k, j = m2b[i]; o = out[k][j]; assert o["label"] == "hotspot"
    if any(c["key"] == k and iou(c["points"], o["points"]) >= 0.5 for c in conf): log["證實保護"] += 1; continue
    r = o.get("reason")
    if r and reasons_all[r] <= 1: log["文字保護"] += 1; continue
    if r: reasons_all[r] -= 1
    out[k][j] = {"label": "solar_panel", "points": o["points"]}; log["凸起和亮點都低 → 正常"] += 1
lost = {o.get("reason") for x in h.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and all(len(out[k]) == len(h[k]) for k in h)
assert all([o["points"] for o in out[k]] == [o["points"] for o in h[k]] for k in h)
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
hs = lambda d: sum(o["label"] == "hotspot" for x in d.values() for o in x)
zero = sum(1 for k in h if any(o["label"] == "hotspot" for o in h[k]) and not any(o["label"] == "hotspot" for o in out[k]))
v96 = json.load(open(r"D:\project\submissions\v96_uniform143_on_v63h.json", encoding="utf-8"))
ov = sum(1 for i in np.where(sel)[0] if v96[m2b[i][0]][m2b[i][1]]["label"] == "solar_panel")
print(dict(log)); print(f"熱斑 v63h {hs(h)} → v98 {hs(out)}；熱斑歸零的圖 {zero}；和 v96 重疊 {ov}")
print(f"這 176 個的中位：凸起 ZE {np.median(F68['ZE_O'][sel]):.2f}、白點 {np.median(F20[sel, 0]):.1f}（v63h 其他彩色熱斑 {np.median(F68['ZE_O'][h63 & ~sel]):.2f} / {np.median(F20[h63 & ~sel, 0]):.1f}）")
