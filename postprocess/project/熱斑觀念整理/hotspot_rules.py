# -*- coding: utf-8 -*-
"""熱斑規則（優化版）：輸入一張「灰階」熱影像 + 這張圖所有模組的四點框，輸出每片模組的分數與判斷。
彩色（偽彩色）熱影像請先用調色盤反查轉成灰階（亮 = 熱），再丟進來。
不需要任何答案或人工判斷，新的測試圖（Private）可以直接跑。

規則
  R1 亮點規則（優化）：模組內部（先切掉四周 5% 邊緣）的 99.5 百分位亮度，
     和「中心最近的 16 片模組」比 → robust z = (自己 − 鄰居中位數) / max(1.4826×MAD, 1)
     原版是和 8 片比、不切邊。依據：Bommes et al. 2022（arXiv 2204.02733）用「鄰居中位數」相對溫度、
     切邊去掉框邊/支架干擾。訓練集留一群組：G02 AP 0.31→0.43、G04 0.92→0.98。
  R2 均勻模組不是熱斑：模組內 (p98 − p20) 和最近 8 片比的 robust z < 0.64 → 內部沒有變化 → 不是熱斑。
     訓練集 99% 真熱斑 ≥ 0.64；文獻：整片均勻變熱用溫度規則幾乎分不出來（AUROC 59）。
  R3 框到空氣：框內 > 50% 是黑色遮罩（≤ 20）→ 不是模組（訓練答案 56,000 框只有 3 個）。

用法
  from hotspot_rules import module_scores, decide
  s = module_scores(gray_uint8, [quad1, quad2, ...])   # quad = [[x,y]*4]
  label = decide(s)                                     # 'hotspot' / 'solar_panel' / 'drop'
一張圖少於 4 片模組時，z 無法計算（回傳 nan，decide 判為 solar_panel）。
"""
import cv2
import numpy as np

W, H = 100, 60
PEAK_K = 16       # R1 鄰居數
UNIFORM_K = 8     # R2 鄰居數
UNIFORM_THR = 0.64
AIR_THR = 0.5
# R1 門檻：訓練集 G01–G04 合併 F1 最佳 = 2.0（R1+R2 一起用時）；留一群組時 G01/G02/G03 也選 2.0、G04 選 3.0
THRESHOLDS = {"peak_z": 2.0}
# R4 自己比（2026-11-29，使用者看 train_0592：整排模組一起變亮不是熱斑）：
#    self = 切邊後 p99.5 − 整片中位數，和 16 片鄰居比的 robust z >= 1.5（局部發熱才會比自己其他地方熱）
# R5 亮線不是熱斑（使用者：橫桿）：最熱點所在熱區（>= 中位 + 0.6×(最熱 − 中位)）長 > 40% 模組長、粗 <= 15% 模組寬
#    → 橫桿 / 邊框 / 框歪帶到的縫。15% 小於一欄電池片（1/6），二極體一串（約 1/3 寬）不會被刪。
#    訓練集（exp25i）：R1+R2 F1 0.580 → 加 R4+R5 0.634，真熱斑 426 個一個都沒少；門檻在訓練集選（輕微樂觀）。
SELF_THR = 1.5
BAR_LEN, BAR_THK = 0.4, 0.15


def _is_bar(c):
    pk, md = c.max(), np.median(c)
    m = (c >= md + 0.6 * (pk - md)).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    y, x = np.unravel_index(np.argmax(c), c.shape)
    k = lab[y, x]
    return bool(st[k, cv2.CC_STAT_WIDTH] > BAR_LEN * c.shape[1] and st[k, cv2.CC_STAT_HEIGHT] <= BAR_THK * c.shape[0])


def _order(p):
    p = np.asarray(p, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    s, d = p.sum(1), np.diff(p, axis=1)[:, 0]
    q = np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[3] - q[0]):
        q = np.float32([q[1], q[2], q[3], q[0]])
    return q


def _robust_z(v, cents, k):
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    if len(v) < 4:
        return out
    for i in range(len(v)):
        d = np.linalg.norm(cents - cents[i], axis=1)
        d[i] = np.inf
        nv = v[np.argsort(d)[:min(k, len(v) - 1)]]
        nv = nv[~np.isnan(nv)]
        if len(nv) < 3 or np.isnan(v[i]):
            continue
        m = np.median(nv)
        out[i] = (v[i] - m) / max(1.4826 * np.median(np.abs(nv - m)), 1.0)
    return out


def module_scores(gray, quads):
    g = gray.astype(np.float32)
    peak, spread, black, cents, selfv, bars = [], [], [], [], [], []
    for pts in quads:
        p = np.asarray(pts, np.float32)
        if len(p) == 2:
            (x0, y0), (x1, y1) = p
            p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        q = _order(p)
        M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        c = cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_LINEAR)
        ci = c[3:-3, 5:-5]
        peak.append(np.percentile(ci, 99.5))
        selfv.append(peak[-1] - np.median(c))
        bars.append(_is_bar(ci))
        m = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        black.append(float((gray[m > 0] <= 20).mean()) if m.any() else 1.0)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        v = g[m]
        spread.append(np.percentile(v, 98) - np.percentile(v, 20) if v.size >= 20 else np.nan)
        cents.append(p.mean(0))
    cents = np.array(cents)
    return {"peak_z": _robust_z(peak, cents, PEAK_K),
            "uniform_z": _robust_z(spread, cents, UNIFORM_K),
            "black": np.array(black),
            "self_z": _robust_z(selfv, cents, PEAK_K),
            "bar": np.array(bars, bool)}


def r45_ok(s, j):
    """R4 + R5：比自己熱（self_z >= SELF_THR）而且最熱點不是細長亮線。"""
    sz = s["self_z"][j]
    return (not np.isnan(sz)) and sz >= SELF_THR and not s["bar"][j]


def decide(s, peak_thr=None, use_r45=True):
    t = THRESHOLDS["peak_z"] if peak_thr is None else peak_thr
    out = []
    for j, (pz, uz, b) in enumerate(zip(s["peak_z"], s["uniform_z"], s["black"])):
        if b > AIR_THR:
            out.append("drop")
        elif not np.isnan(pz) and pz >= t and not (not np.isnan(uz) and uz < UNIFORM_THR) and (not use_r45 or r45_ok(s, j)):
            out.append("hotspot")
        else:
            out.append("solar_panel")
    return out
