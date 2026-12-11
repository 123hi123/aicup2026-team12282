# -*- coding: utf-8 -*-
"""EO OBB 偵測器翻轉 TTA（原圖、左右、上下、左右+上下）：只收 crack 框，座標翻回原圖。

    python tools/eo_crack_tta.py --weights <best.pt> --imgsz 1600 --out outputs/eo_obb_all/test_tta_1600.json

輸出 {key: [{"view": 0-3, "conf": c, "points": [[x,y]*4]}]}，由後續腳本對到模組框、算幾個視角同意。
"""
import argparse
import json
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1600)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--source", default="data/test/EO/image")
    ap.add_argument("--prefix", default="test/EO/image")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    crack = [i for i, n in model.names.items() if n == "crack"][0]
    out = {}
    names = sorted(f for f in os.listdir(a.source) if f.lower().endswith(".jpg"))
    for n, f in enumerate(names):
        img = cv2.imdecode(np.fromfile(os.path.join(a.source, f), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        views = [img, img[:, ::-1], img[::-1], img[::-1, ::-1]]
        objs = []
        rs = model.predict([np.ascontiguousarray(v) for v in views], imgsz=a.imgsz, conf=a.conf, iou=0.5, max_det=500, verbose=False)
        for vi, r in enumerate(rs):
            if r.obb is None or not len(r.obb):
                continue
            for c, pts, sc in zip(r.obb.cls.cpu().numpy(), r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()):
                if int(c) != crack:
                    continue
                p = pts.astype(float)
                if vi in (1, 3):
                    p[:, 0] = w - 1 - p[:, 0]
                if vi in (2, 3):
                    p[:, 1] = h - 1 - p[:, 1]
                objs.append({"view": vi, "conf": round(float(sc), 4), "points": p.tolist()})
        out[f"{a.prefix}/{f}"] = objs
        if n % 100 == 0:
            print(f"{n}/{len(names)}", flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"))
    print(f"完成 {len(out)} 張，crack 框 {sum(len(v) for v in out.values())} → {a.out}")


if __name__ == "__main__":
    main()
