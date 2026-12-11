"""實驗 90：真正的資料前處理用在彩色測試圖（使用者選：彩色接著做）。
前處理（同實驗 89，參數不變）：調色盤反查成灰階（同 exp38）→ 導向濾波 → 小波去雜訊（db4、3 層）。
處理後的影像上重算：重建器 A（用『處理後的』灰階訓練正常模組重新訓練，實驗 89 的裁切）、自己比的峰值（p99.5 − 中位數）、和鄰居比 R1。
對照：同一份程式在原圖（調色盤灰階）上算。模組 = v46 的彩色框（順序同 exp20 / exp38，才能用既有的校正）。
評估（都來自 Public 反推，計算前固定）：
  S1 = 128 個彩色『證實』新增（v36 → v47 反推約 42–46% 是真熱斑）：分數要排前面 → A1 = 排名中位百分位（現有最好：重建 + 白點融合 0.862；頻段融合 0.905）。
  S2 = v64 恢復的 47 個（反推約 9–11% 是真熱斑）：要排後面。
  分辨力 = S1 vs S2 的 AUC；理論上限（完美分數）= 0.44×0.90 + 0.5×(0.44×0.10 + 0.56×0.90) ≈ 0.67。
過關：前處理版融合 A1 ≥ 0.90（同一個代理指標已用很多次，標準提高）且 分辨力 ≥ 原圖版 + 0.05。過關也只是提示，真正答案要上傳。
只新增 exp90 程式與 outputs/exp90，不改任何既有檔案、不建上傳檔。"""
import glob, json, os, sys, time
import cv2, numpy as np
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding="utf-8")
src = open(r"D:\project\熱斑觀念整理\exp89_true_preprocess.py", encoding="utf-8").read()
exec(src.split('print("\\n== 1.')[0])     # prep、fit、score、pad、TR（O_X / P_X）、y、C81、R、iou、tm、h(v63h)、read
from ir_preprocess_view import is_color, estimate_palette, palette_gray
O90 = "outputs/exp90"; os.makedirs(O90, exist_ok=True); FC90 = O90 + "/colour_feats.npz"
v46 = json.load(open(r"D:\project\submissions\v46.json", encoding="utf-8")); PJ = lambda o: json.dumps(o["points"])
paths = sorted(glob.glob("data/test/IR/image/*.jpg")); col = [p for p in paths if is_color(read(p))]; pal = estimate_palette(col)
if not os.path.exists(FC90):
    acc = {k: [] for k in ("key", "pts", "O_X", "P_X", "O_self", "P_self", "O_pz", "P_pz")}
    for p in col:
        k = "test/IR/image/" + os.path.basename(p); g = np.clip(palette_gray(read(p), pal), 0, 255).astype(np.float64)
        objs = [o for o in v46.get(k, []) if o["label"] in ("solar_panel", "hotspot")]
        if not objs: continue
        quads = [o["points"] for o in objs]; ims = {"O": g, "P": prep(g, pv_mask(g.shape, quads))}
        for t, x in ims.items():
            xf = x.astype(np.float32); cr = [C81.crop(xf, q, R._order) for q in quads]
            acc[f"{t}_X"].append(np.array([np.clip((c[3:-3, 5:-5] - np.median(c[3:-3, 5:-5])) / 32, -3, 3) for c, _ in cr], np.float32))
            acc[f"{t}_self"].append(np.array([np.percentile(c[3:-3, 5:-5], 99.5) - np.median(c[3:-3, 5:-5]) for c, _ in cr]))
            acc[f"{t}_pz"].append(R.module_scores(xf, quads)["peak_z"] if len(quads) >= 4 else np.full(len(quads), np.nan))
        acc["key"] += [k] * len(objs); acc["pts"] += [PJ(o) for o in objs]
    np.savez(FC90, **{k: (np.array(v) if k in ("key", "pts") else np.concatenate(v)) for k, v in acc.items()}); print(f"彩色特徵完成 {time.time() - t0:.0f}s", flush=True)
C = dict(np.load(FC90)); n = len(C["key"])
E = np.load("outputs/exp20_color.npz"); A = E["A"].astype(bool); Yv = E["Y"].astype(bool); SELF = E["F"][:, 0]; assert len(A) == n, (len(A), n)
# S2：v64 比 v63h 多出的熱斑（隊友框）→ 對回 v46 框
v64 = json.load(open(r"D:\project\submissions\v64_noR2.json", encoding="utf-8")); S2 = np.zeros(n, bool); idx = {}
for i, (k, pj) in enumerate(zip(C["key"], C["pts"])): idx.setdefault(k, []).append(i)
for k in v64:
    if k not in idx: continue
    for j, o in enumerate(v64[k]):
        if o["label"] == "hotspot" and h[k][j]["label"] != "hotspot":
            best = max(((iou(o["points"], json.loads(C["pts"][i])), i) for i in idx[k]), default=(0, -1))
            if best[0] >= 0.5: S2[best[1]] = True
print(f"彩色模組 {n}；S1（證實）{A.sum()}；S2（v64 恢復、反推約 10% 真）{S2.sum()}；兩者重疊 {(A & S2).sum()}")
# 重建器：原圖版用原圖灰階訓練正常模組；前處理版用前處理後的
REC = {}
for t in ("O", "P"):
    net = fit(pad(TR[f"{t}_X"]), np.where(~y)[0]); REC[t] = score(net, pad(C[f"{t}_X"]), np.arange(n)); print(f"  重建器 {t} 完成 {time.time() - t0:.0f}s", flush=True)
rank = lambda v: np.nan_to_num(v, nan=-1e9).argsort().argsort() / len(v)
SC = {"白點 self（v20，原圖彩色）": SELF,
      "峰值 原圖": C["O_self"], "峰值 前處理": C["P_self"],
      "R1 和鄰居比 原圖": C["O_pz"], "R1 和鄰居比 前處理": C["P_pz"],
      "重建 原圖": REC["O"], "重建 前處理": REC["P"],
      "融合 重建原圖 + 白點（現有）": rank(REC["O"]) + rank(SELF),
      "融合 重建前處理 + 白點": rank(REC["P"]) + rank(SELF),
      "融合 重建前處理 + 峰值前處理": rank(REC["P"]) + rank(C["P_self"]),
      "融合 重建原圖 + 峰值原圖": rank(REC["O"]) + rank(C["O_self"])}
print(f"\n{'分數':26s} | A1 證實排名（越高越好）| S2 排名（越低越好）| 分辨力 S1 vs S2（上限約 0.67）| 和 v46 AUC")
out = {}
for nm, s in SC.items():
    r = rank(s); a1, a2 = float(np.median(r[A])), float(np.median(r[S2])); m = A | S2; sep = float(roc_auc_score(A[m], r[m])); b1 = float(roc_auc_score(Yv, r))
    out[nm] = dict(A1=a1, S2=a2, sep=sep, B1=b1); print(f"{nm:26s} | {a1:.3f} | {a2:.3f} | {sep:.3f} | {b1:.3f}")
o, p = out["融合 重建原圖 + 白點（現有）"], max((out[k] for k in ("融合 重建前處理 + 白點", "融合 重建前處理 + 峰值前處理")), key=lambda d: d["A1"])
ok = p["A1"] >= 0.90 and p["sep"] >= o["sep"] + 0.05
print(f"\n過關判斷（前處理融合裡 A1 較高的那個）：A1 {p['A1']:.3f}（要 ≥ 0.90）、分辨力 {p['sep']:.3f}（要 ≥ {o['sep'] + 0.05:.3f}）→ {'過' if ok else '沒過'}")
json.dump(dict(scores=out, passed=bool(ok)), open(O90 + "/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"完成 {time.time() - t0:.0f}s")
