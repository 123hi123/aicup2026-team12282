# -*- coding: utf-8 -*-
"""傅立葉帶阻殘差（教授建議；不用訓練），灰階 IR 熱斑真假分數。只需要 numpy + opencv-python。

物理：反光 = 大片柔和光暈（低頻）；橫桿、電池格線 = 規律條紋（特定頻率）；真熱斑 = 集中小亮點（高頻、不規律）。
做法：模組拉正 100×60（長邊當寬）→ 切邊 [3:-3, 5:-5] → 減自己中位數、除以 32、截 [-3, 3]
      → 2D FFT，去掉直流與半徑 ≤ 3 的低頻、最強的一列和一行頻率 → 反轉換 → 殘差正值 p99.5 = 分數。
門檻：0.61（灰階訓練集；留組挑出的門檻 0.60–0.66 都很接近）。分數 < 0.61 → 多半不是熱斑。
訓練集（接在橫桿/反光規則後面當閘門，留組驗證）：F1 0.682 → 0.840，誤判 379 → 92，抓到 426 → 388。

用法：
  只產生報告：python fourier_check.py --sub 上傳檔.json --root 測試圖資料夾 --report 報告.csv
  只過濾新增：python fourier_check.py --sub 新檔.json --root 測試圖資料夾 --report 報告.csv --ref 原本的檔.json --out 輸出.json
      只會把「新檔有、原本的檔沒有」且分數 < 0.61 的熱斑改回 solar_panel。彩色 IR 自動跳過（彩色實測沒有幫助）。
"""
import argparse, csv, json, os
import cv2
import numpy as np

W, H, THR = 100, 60, 0.61


def is_color(im):
    px = im.astype(np.int16)
    return float((px.max(2) - px.min(2)).mean()) > 2.0


def quad(p):
    p = np.asarray(p, np.float32)
    if len(p) == 2:
        (x0, y0), (x1, y1) = p
        p = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if len(p) != 4:
        p = cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)
    return p


def order(p):
    s, d = p.sum(1), np.diff(p, axis=1)[:, 0]
    q = np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[3] - q[0]):
        q = np.float32([q[1], q[2], q[3], q[0]])
    return q


def crop(gray, pts):
    M = cv2.getPerspectiveTransform(order(quad(pts)), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    c = cv2.warpPerspective(gray.astype(np.float32), M, (W, H))[3:-3, 5:-5]
    return np.clip((c - np.median(c)) / 32, -3, 3).astype(np.float32)


_h, _w = H - 6, W - 10
_rad = np.hypot(np.fft.fftfreq(_h)[:, None] * _h, np.fft.fftfreq(_w)[None, :] * _w)


def fourier_score(c):
    F = np.fft.fft2(c); mag = np.abs(F); m = np.ones_like(mag); m[_rad <= 3] = 0; mm = mag * m
    r0 = np.argmax(mm.max(1)); c0 = np.argmax(mm.max(0))
    m[r0, :] = 0; m[(-r0) % _h, :] = 0; m[:, c0] = 0; m[:, (-c0) % _w] = 0
    return float(np.percentile(np.clip(np.real(np.fft.ifft2(F * m)), 0, None), 99.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True); ap.add_argument("--root", required=True); ap.add_argument("--report", required=True)
    ap.add_argument("--ref"); ap.add_argument("--out"); ap.add_argument("--thr", type=float, default=THR)
    a = ap.parse_args()
    if bool(a.ref) != bool(a.out):
        raise SystemExit("--ref 和 --out 要一起給（或都不給 = 只產生報告）")
    sub = json.load(open(a.sub, encoding="utf-8")); out = json.loads(json.dumps(sub))
    ref = json.load(open(a.ref, encoding="utf-8")) if a.ref else None; P = lambda o: json.dumps(o["points"])
    hk = [k for k, x in sub.items() if "/IR/" in k and any(o["label"] == "hotspot" for o in x)]
    missing = [k for k in hk if not os.path.exists(os.path.join(a.root, *k.split("/")[1:]))]
    if hk and len(missing) > 0.1 * len(hk):
        raise SystemExit(f"有熱斑的 IR 圖 {len(hk)} 張，找不到 {len(missing)} 張 → --root 可能錯了，中止")
    rows, changed = [], 0
    for k in hk:
        path = os.path.join(a.root, *k.split("/")[1:])
        if not os.path.exists(path): continue
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if im is None or is_color(im): continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        href = {P(o) for o in ref.get(k, []) if o["label"] == "hotspot"} if ref else set()
        for i, o in enumerate(sub[k]):
            if o["label"] != "hotspot": continue
            s = fourier_score(crop(g, o["points"])); new = ref is not None and P(o) not in href
            rows.append([k, i, round(s, 4), "低（多半不是熱斑）" if s < a.thr else "高", "新增" if new else ("原有" if ref else "")])
            if new and s < a.thr:
                o2 = next((x for x in ref.get(k, []) if P(x) == P(o)), None)
                out[k][i] = json.loads(json.dumps(o2)) if o2 else {**{x: y for x, y in o.items() if x != "reason"}, "label": "solar_panel"}
                changed += 1
    with open(a.report, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["key", "index", "傅立葉分數", "判斷", "新增或原有"]); w.writerows(rows)
    print(f"灰階熱斑 {len(rows)} 個，分數低於 {a.thr}：{sum(r[3].startswith('低') for r in rows)} 個 → {a.report}")
    if a.out:
        lost = {o.get('reason') for x in sub.values() for o in x if o.get('reason')} - {o.get('reason') for x in out.values() for o in x if o.get('reason')}
        if lost: raise SystemExit(f"有原因句子會消失 {lost} → 中止，不輸出")
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False); print(f"改回 solar_panel {changed} 個 → {a.out}")


if __name__ == "__main__":
    main()
