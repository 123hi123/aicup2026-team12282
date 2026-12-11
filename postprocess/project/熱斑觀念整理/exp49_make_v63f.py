"""實驗 49：v63f = v63（隊友檔，IR 熱斑全部換成我們 v59 的）+ 灰階閘門（重建誤差 ≥ 0.55 且 傅立葉 ≥ 0.61，訓練集 F1 0.682 → 0.866）
                + 彩色新增（v60 的 87 個，重建 A + 白點，對到隊友框）。使用者決定：熱斑用我們全部的方法。
先檢查（計算前寫下）：重建器用「全部灰階訓練正常模組」重訓一次，測試灰階正常模組（隊友框）超過 0.55 的比例，
要和訓練（留組分數）接近，差 ≤ 5 個百分點才用；不過就只用傅立葉。
閘門只作用在 v63 的灰階熱斑（我們的），沒過兩關的改回 solar_panel；文字保護。輸出 D:\\project\\submissions\\v63f_ours_full.json"""
import collections, json, os, sys
import cv2, numpy as np, torch
sys.stdout.reconfigure(encoding="utf-8")
exec(open(r"D:\project\熱斑觀念整理\exp37_recon_anomaly.py", encoding="utf-8").read().split("S = np.full")[0])   # X、y、fit、score、AE
sys.path.insert(0, "tools"); sys.path.insert(0, r"D:\project\給隊友\pv-hotspot-reflection\scripts")
import fourier_check as FC
from ir_preprocess_view import read
REC_T, FOU_T = 0.55, 0.61
Xtrain = X.copy(); net, ep, vl = fit(np.where(~y)[0]); print(f"重建器（全部灰階正常模組）{ep} epoch")
rtr = np.load(r"D:\aicup_pv_baseline\outputs\exp29\recon_score_all.npy")
v63 = json.load(open(r"D:\project\submissions\v63_ours_hotspot.json", encoding="utf-8"))
tm = json.load(open(r"D:\project\submissions\隊友_0854\sub_v2_crack12_tmhot.json", encoding="utf-8"))
crops, meta = [], []
for k, objs in v63.items():
    if "/IR/" not in k: continue
    im = read(os.path.join("data", *k.split("/"))); px = im.astype(np.int16)
    if float((px.max(2) - px.min(2)).mean()) > 2.0: continue
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    for i, o in enumerate(objs):
        if o["label"] in ("solar_panel", "hotspot"): crops.append(FC.crop(g, o["points"])); meta.append((k, i, o["label"]))
Xt = np.pad(np.array(crops, np.float32), ((0, 0), (2, 2), (3, 3)))
X = np.concatenate([Xtrain, Xt]); sr = score(net, np.arange(len(Xtrain), len(X))); sf = np.array([FC.fourier_score(c) for c in crops])
lab = np.array([m[2] for m in meta]); nrm = lab == "solar_panel"
p_tr = (rtr[~y] >= REC_T).mean(); p_te = (sr[nrm] >= REC_T).mean()
rec_ok = abs(p_te - p_tr) <= 0.05
print(f"重建器 正常模組超過 {REC_T}：訓練 {p_tr:.3f} 測試 {p_te:.3f} → {'可以搬' if rec_ok else '不能搬（只用傅立葉）'}")
print(f"傅立葉 正常模組超過 {FOU_T}：測試 {(sf[nrm] >= FOU_T).mean():.3f}（訓練 0.065）")
hot = lab == "hotspot"; passg = (sf >= FOU_T) & ((sr >= REC_T) if rec_ok else True)
print(f"我們的灰階熱斑 {hot.sum()} 個，通過閘門 {(hot & passg).sum()} 個")
out = json.loads(json.dumps(v63)); log = collections.Counter()
reasons_all = collections.Counter(o["reason"] for x in out.values() for o in x if o.get("reason"))
for (k, i, l), ok in zip(meta, passg):
    if l != "hotspot" or ok: continue
    o = out[k][i]; r = o.get("reason")
    if r and reasons_all[r] <= 1: log["文字保護"] += 1; continue
    if r: reasons_all[r] -= 1
    o2 = {kk: vv for kk, vv in o.items() if kk != "reason"}; o2["label"] = "solar_panel"; out[k][i] = o2; log["灰階閘門擋下"] += 1
# 彩色新增
src = open(r"D:\project\熱斑觀念整理\exp44_make_v61_merge.py", encoding="utf-8").read(); ns = {}
exec(src.split("colour = {}")[0].split("TM =")[0] + "\n" + "def poly(pts):" + src.split("def poly(pts):")[1].split("colour = {}")[0], ns)
iou = ns["iou"]; adds = json.load(open(r"D:\project\熱斑觀念整理\changes\hotspot_add_colour_recon.json", encoding="utf-8"))
hot_r = collections.Counter(o["reason"] for x in out.values() for o in x if o["label"] == "hotspot" and o.get("reason")); glob_r = hot_r.most_common(1)[0][0]
for a in adds:
    k = a["key"]; cand = [(iou(a["points"], b["points"]), j) for j, b in enumerate(out.get(k, []))]
    if not cand or max(cand)[0] < 0.5: log["彩色對不到"] += 1; continue
    s, j = max(cand); o = out[k][j]
    if o["label"] != "solar_panel": log["彩色已是熱斑"] += 1; continue
    rs = collections.Counter(x["reason"] for x in out[k] if x["label"] == "hotspot" and x.get("reason")).most_common(1)
    o2 = dict(o); o2["label"] = "hotspot"; o2["reason"] = rs[0][0] if rs else glob_r; out[k][j] = o2; log["彩色新增"] += 1
lost = {o.get("reason") for x in tm.values() for o in x if o.get("reason")} - {o.get("reason") for x in out.values() for o in x if o.get("reason")}
assert not lost and set(out) == set(tm) and all(len(out[k]) == len(tm[k]) for k in tm)
json.dump(out, open(r"D:\project\submissions\v63f_ours_full.json", "w", encoding="utf-8"), ensure_ascii=False)
print(dict(log)); print("v63f 熱斑", sum(o["label"] == "hotspot" for x in out.values() for o in x))
