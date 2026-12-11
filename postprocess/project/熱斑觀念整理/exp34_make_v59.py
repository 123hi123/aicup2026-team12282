"""實驗 34：做 v59 = v58 + 三條新規則（橫桿、單片反光、共享光暈），只用來過濾 v58 的灰階 R1 新增（119 個）。
不動 v46 原本的熱斑（v32 教訓：不刪灰階熱斑），不動彩色、裂紋、EO。被過濾的新增還原成 v46 原本的物件（含原本文字）。
規則和門檻完全照訓練集實驗 31–33（不在測試集調）：
  橫桿：最亮點所在熱區（≥ 中位 + 0.6×(峰−中位)）高 > 30% 且寬 ≤ 20%（拉正後長邊為寬）
  單片反光：該熱區面積 > 5%，且 0.3 門檻面積 / 0.6 門檻面積 > 1.5
  共享光暈：模糊（σ3）後最亮點換回原圖座標，0.5 × 模組短邊內至少 1 片別的模組（peak_z ≥ 1）的光暈中心
原檔 v58、v46 不改；輸出 D:\\project\\submissions\\v59_lit_r45_refl.json"""
import json, os, sys, collections
import cv2, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\project\熱斑觀念整理"); import hotspot_rules as R
os.chdir(r"D:\aicup_pv_baseline"); sys.path.insert(0, "tools")
from ir_preprocess_view import is_color, read
V46 = r"D:\project\submissions\v46.json"; V58 = r"D:\project\submissions\v58_lit_r45.json"
OUT = r"D:\project\submissions\v59_lit_r45_refl.json"
v46 = json.load(open(V46, encoding="utf-8")); v58 = json.load(open(V58, encoding="utf-8"))
P = lambda o: json.dumps(o["points"])
def quad(p):
    p = np.asarray(p, np.float32)
    return np.float32([[p[0, 0], p[0, 1]], [p[1, 0], p[0, 1]], [p[1, 0], p[1, 1]], [p[0, 0], p[1, 1]]]) if len(p) == 2 else p
def comp(c, f):
    pk, md = c.max(), np.median(c); m = (c >= md + f * (pk - md)).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); yy, xx = np.unravel_index(np.argmax(c), c.shape); k = lab[yy, xx]
    return st[k, cv2.CC_STAT_WIDTH] / c.shape[1], st[k, cv2.CC_STAT_HEIGHT] / c.shape[0], st[k, cv2.CC_STAT_AREA] / c.size
out = json.loads(json.dumps(v58)); log = collections.Counter(); removed = []
for k, objs58 in v58.items():
    if "/IR/" not in k: continue
    h46 = {P(o) for o in v46.get(k, []) if o["label"] == "hotspot"}
    adds = [i for i, o in enumerate(objs58) if o["label"] == "hotspot" and P(o) not in h46]
    if not adds: continue
    im = read(os.path.join("data", *k.split("/")))
    if is_color(im): log["彩色（不該有新增）"] += 1; continue
    g = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im)
    mods = [o for o in v46[k] if o["label"] in ("solar_panel", "hotspot")]       # 和 v58 R1 當時同一組模組
    s = R.module_scores(g, [o["points"] for o in mods]); pz = s["peak_z"]
    gf = g.astype(np.float32); PX, PY, SH, F = [], [], [], []
    for o in mods:
        p = quad(o["points"]); qd = R._order(p); M = cv2.getPerspectiveTransform(qd, np.float32([[0, 0], [R.W, 0], [R.W, R.H], [0, R.H]]))
        c = cv2.warpPerspective(gf, M, (R.W, R.H))[3:-3, 5:-5]
        wf, hf, a6 = comp(c, 0.6); _, _, a3 = comp(c, 0.3); F.append((wf, hf, a6, a3))
        cb = cv2.GaussianBlur(c, (0, 0), 3); yy, xx = np.unravel_index(np.argmax(cb), cb.shape)
        pt = cv2.perspectiveTransform(np.float32([[[xx + 5, yy + 3]]]), np.linalg.inv(M))[0, 0]
        PX.append(pt[0]); PY.append(pt[1]); SH.append(min(np.linalg.norm(qd[1] - qd[2]), np.linalg.norm(qd[0] - qd[1])))
    PX, PY, SH = map(np.array, (PX, PY, SH)); pos = {P(o): j for j, o in enumerate(mods)}
    orig = {P(o): o for o in v46[k]}
    for i in adds:
        j = pos.get(P(objs58[i]))
        if j is None: log["新增對不到 v46 模組（保留）"] += 1; continue
        wf, hf, a6, a3 = F[j]
        cross = hf > 0.3 and wf <= 0.2
        refl = a6 > 0.05 and a3 / max(a6, 1e-3) > 1.5
        o_ = np.arange(len(mods)) != j
        shared = int(((np.hypot(PX[o_] - PX[j], PY[o_] - PY[j]) < 0.5 * SH[j]) & (pz[o_] >= 1.0)).sum()) >= 1
        why = "橫桿" if cross else "單片反光" if refl else "共享光暈" if shared else None
        if why:
            out[k][i] = json.loads(json.dumps(orig[P(objs58[i])])); log["還原：" + why] += 1; removed.append((k, why))
        else:
            log["保留新增"] += 1
cnt = lambda d: collections.Counter(o["label"] for x in d.values() for o in x)
rs = lambda d: {o.get("reason") for x in d.values() for o in x if o.get("reason")}
assert rs(out) >= rs(v58), "有原因句子不見了"
assert {k: len(x) for k, x in out.items()} == {k: len(x) for k, x in v58.items()}
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print(dict(log)); print("v58", dict(cnt(v58))); print("v59", dict(cnt(out))); print("原因句子數 v58", len(rs(v58)), "v59", len(rs(out)))
print("還原的圖數", len({k for k, _ in removed})); print(OUT)
