# -*- coding: utf-8 -*-
"""接線盒規則（使用者照片：接線盒固定在模組同一端，會正常發熱）。

每片模組：在模組內（內縮 3 px）找最亮點，記錄它在模組外接框內的相對位置 (u, v) 與亮點值（5×5 平均）。
每張影像：(u, v) 的 2D 眾數格（0.2 一格）= 接線盒位置；距離眾數 < 0.15 的模組 = 「亮點在接線盒位置」。
jb_z：在接線盒位置的模組之間，亮點值的 robust z（中位數 / MAD）。亮點在接線盒位置且 jb_z 低 → 正常的接線盒發熱。

    from jbox_rule import image_jbox   # image_jbox(gray_or_index_img, list_of_quads) -> (at_jb[bool], jb_z[float], frac_at_mode)
"""
import cv2
import numpy as np


def image_jbox(img, quads):
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    uv, val = [], []
    for q in quads:
        p = np.asarray(q, np.float32)
        if len(p) != 4:
            p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
        m = np.zeros(g.shape, np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
        if m.sum() < 20:
            uv.append((np.nan, np.nan)); val.append(np.nan); continue
        gg = np.where(m, g, -1e9)
        y, x = np.unravel_index(np.argmax(gg), g.shape)
        x0, y0 = p.min(0); x1, y1 = p.max(0)
        uv.append(((x - x0) / max(x1 - x0, 1), (y - y0) / max(y1 - y0, 1)))
        val.append(float(g[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].mean()))
    uv, val = np.array(uv, float), np.array(val, float)
    ok = ~np.isnan(val)
    at = np.zeros(len(val), bool); z = np.full(len(val), np.nan)
    if ok.sum() < 4:
        return at, z, 0.0
    b = np.clip((uv[ok] / 0.2).astype(int), 0, 4)
    cnt = np.zeros((5, 5)); np.add.at(cnt, (b[:, 0], b[:, 1]), 1)
    i, j = np.unravel_index(np.argmax(cnt), cnt.shape)
    sel = uv[ok][(b[:, 0] == i) & (b[:, 1] == j)]
    mode = np.median(sel, 0)
    d = np.linalg.norm(uv - mode, axis=1)
    at = ok & (d < 0.15)
    if at.sum() >= 3:
        v = val[at]; med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826 + 1e-3
        z[at] = (val[at] - med) / mad
    return at, z, float(at.sum() / ok.sum())
