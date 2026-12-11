# -*- coding: utf-8 -*-
"""模組「內部台階」特徵（使用者洞察：條狀 / 大面積熱斑有清楚邊界，正常暖模組均勻或只有平緩漸層）。

全部特徵只用模組內像素的「排名」→ 對任何單調的上色 / 色階 / gamma 完全不變（灰階訓練 = 彩色測試）。
模組拉正成 60×100（6×10 電池片格），去掉邊緣 4%，像素換成模組內百分位 r ∈ [0,1]：
  cells   每格中位 r（60 格）
  hotfrac Otsu 分出熱格比例
  sep     熱格像素 vs 冷格像素的 Mann-Whitney AUC（台階 → 接近 1；均勻 → ~0.5）
  jump    熱冷交界相鄰格的 |Δr| 平均 ÷ 所有相鄰格 |Δr| 平均（台階 → 大；漸層 → ~1）
  third   長邊三等分（旁路二極體子串）最熱一段 vs 其他兩段的 AUC
  step    = sep × min(jump/3, 1)，且 hotfrac 在 5%–75% 才算

    from inner_step import feats   # feats(gray_or_index_img, quad) -> dict
"""
import cv2
import numpy as np

W, H = 60, 100


def order_quad(p):
    p = np.asarray(p, np.float32)
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    c = p.mean(0)
    a = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(a)]
    s = p.sum(1)
    p = np.roll(p, -int(np.argmin(s)), 0)          # 左上開始，順時針
    if np.linalg.norm(p[1] - p[0]) > np.linalg.norm(p[3] - p[0]):   # 讓長邊是 H 方向
        p = p[[0, 3, 2, 1]]
    return p


def auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return 0.5
    x = np.concatenate([a, b])
    r = x.argsort().argsort().astype(np.float64)
    return (r[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / (len(a) * len(b))


def feats(img, quad):
    q = order_quad(quad)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    m = cv2.warpPerspective(img.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
    m = m[4:H - 4, 2:W - 2]
    flat = m.ravel()
    r = (flat.argsort().argsort() / max(len(flat) - 1, 1)).reshape(m.shape)
    hh, ww = r.shape
    ys = np.linspace(0, hh, 11).astype(int); xs = np.linspace(0, ww, 7).astype(int)
    cells = np.array([[np.median(r[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]) for j in range(6)] for i in range(10)])
    v = cells.ravel()
    best, thr = -1, 0.5
    for t in np.unique(v)[:-1]:
        w1 = (v > t).mean()
        if w1 <= 0 or w1 >= 1:
            continue
        b = w1 * (1 - w1) * (v[v > t].mean() - v[v <= t].mean()) ** 2
        if b > best:
            best, thr = b, t
    hot = cells > thr
    hotfrac = hot.mean()
    pix_hot = np.concatenate([r[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel() for i in range(10) for j in range(6) if hot[i, j]] or [np.zeros(0)])
    pix_cold = np.concatenate([r[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel() for i in range(10) for j in range(6) if not hot[i, j]] or [np.zeros(0)])
    rng = np.random.default_rng(0)
    sub = lambda a: a if len(a) <= 1500 else rng.choice(a, 1500, replace=False)  # noqa: E731
    sep = auc(sub(pix_hot), sub(pix_cold))
    d_all, d_bd = [], []
    for i in range(10):
        for j in range(6):
            for di, dj in ((1, 0), (0, 1)):
                i2, j2 = i + di, j + dj
                if i2 < 10 and j2 < 6:
                    d = abs(cells[i, j] - cells[i2, j2])
                    d_all.append(d)
                    if hot[i, j] != hot[i2, j2]:
                        d_bd.append(d)
    jump = (np.mean(d_bd) / (np.mean(d_all) + 1e-6)) if d_bd else 0.0
    t3 = [r[:, k * ww // 3:(k + 1) * ww // 3].ravel() for k in range(3)]
    k = int(np.argmax([np.median(x) for x in t3]))
    third = auc(sub(t3[k]), sub(np.concatenate([t3[j] for j in range(3) if j != k])))
    step = sep * min(jump / 3, 1.0) if 0.05 <= hotfrac <= 0.75 else 0.0
    # v2：像素層級邊界銳利度（台階：邊界梯度遠大於平均；漸層：處處差不多）＋ 黑色背景比例（框歪 / 被切）
    black = float((m <= 8).mean())
    rs = cv2.GaussianBlur(r.astype(np.float32), (0, 0), 1.0)
    gm = np.hypot(cv2.Sobel(rs, cv2.CV_32F, 1, 0), cv2.Sobel(rs, cv2.CV_32F, 0, 1))
    hotpix = np.kron(hot, np.ones((1, 1))).astype(bool)
    hm = cv2.resize(hot.astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST)
    bd = cv2.dilate(hm, np.ones((5, 5), np.uint8)) != cv2.erode(hm, np.ones((5, 5), np.uint8))
    sharp = float(np.percentile(gm[bd], 75) / (np.median(gm) + 1e-6)) if bd.any() else 0.0
    del hotpix
    return dict(hotfrac=hotfrac, sep=sep, jump=jump, third=third, step=step, black=black, sharp=sharp)
