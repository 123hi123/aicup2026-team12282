# -*- coding: utf-8 -*-
"""EO 偵測器的測試風格訓練資料：每張訓練圖多加一張「色調／亮度直方圖對齊到隨機一張測試 EO 圖」的複本。

    python tools/eo_style.py build                    # outputs/eo_obb_style/ds（原圖 + 風格複本，標註相同）
    python tools/eo_style.py train --epochs 50        # YOLOv8s-OBB 1600，結果在 outputs/eo_obb_style/runs/style1600

只用測試影像的整體色彩分佈（每個 LAB 通道的分位數），不用測試答案、不做偽標籤；
和之前估計彩色 IR 調色盤屬同一類「影像統計」。
"""
import argparse
import glob
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "outputs", "eo_obb_all", "ds")
DS = os.path.join(ROOT, "outputs", "eo_obb_style", "ds")
Q = np.linspace(0, 1, 257)


def lab_quantiles(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return [np.quantile(lab[..., c], Q) for c in range(3)]


def match(img, ref_q):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    out = np.empty_like(lab)
    for c in range(3):
        src_q = np.quantile(lab[..., c], Q)
        src_q, idx = np.unique(src_q, return_index=True)
        out[..., c] = np.clip(np.interp(lab[..., c].astype(np.float32), src_q, ref_q[c][idx]), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def build():
    tests = sorted(glob.glob(os.path.join(ROOT, "data", "test", "EO", "image", "*.jpg")))
    refs = []
    for p in tests[::3]:
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        refs.append(lab_quantiles(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)))
    shutil.rmtree(DS, ignore_errors=True)
    rng = np.random.default_rng(0)
    for sp in ("train", "val"):
        os.makedirs(os.path.join(DS, "images", sp)); os.makedirs(os.path.join(DS, "labels", sp))
        for f in sorted(os.listdir(os.path.join(SRC, "images", sp))):
            stem = f[:-4]
            src_img = os.path.join(SRC, "images", sp, f)
            os.link(src_img, os.path.join(DS, "images", sp, f))
            shutil.copy2(os.path.join(SRC, "labels", sp, stem + ".txt"), os.path.join(DS, "labels", sp, stem + ".txt"))
            if sp == "train":
                img = cv2.imdecode(np.fromfile(src_img, np.uint8), cv2.IMREAD_COLOR)
                st = match(img, refs[rng.integers(len(refs))])
                cv2.imencode(".jpg", st, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(os.path.join(DS, "images", sp, stem + "_s.jpg"))
                shutil.copy2(os.path.join(SRC, "labels", sp, stem + ".txt"), os.path.join(DS, "labels", sp, stem + "_s.txt"))
    with open(os.path.join(DS, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("path: {}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: crack\n".format(DS.replace("\\", "/")))
    print("訓練影像", len(os.listdir(os.path.join(DS, "images", "train"))), "→", DS)


def train(a):
    from ultralytics import YOLO
    model = YOLO("yolov8s-obb.pt")
    model.train(data=os.path.join(DS, "data.yaml"), epochs=a.epochs, imgsz=1600, batch=2, workers=2, device=0,
                project=os.path.join(os.path.dirname(DS), "runs"), name="style1600", exist_ok=True, seed=0,
                deterministic=False, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=10, fliplr=0.5, flipud=0.5,
                mosaic=1.0, close_mosaic=10, plots=False, verbose=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("build", "train"))
    ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()
    build() if a.step == "build" else train(a)
