# -*- coding: utf-8 -*-
"""IR 專用旋轉框偵測器（ultralytics YOLOv8-OBB，AGPL-3.0）：只學 IR 的 solar_panel 與 hotspot。

    python tools/ir_obb.py data     # 建立資料集：訓練 = train_stems.txt，驗證 = val_stems.txt（G01、G03）
    python tools/ir_obb.py train --epochs 60 --imgsz 1024 --batch 8
    python tools/ir_obb.py predict --weights <best.pt> --source <IR 影像資料夾> --keys-prefix test/IR/image --out ir_preds.json

標註：labelme 多邊形；4 點直接用，其他點數用最小外接旋轉矩形。類別 0 = solar_panel、1 = hotspot。
預測：agnostic NMS（同一片模組只留一個類別），輸出官方提交格式的 IR 部分（4 點多邊形，無 reason）。
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MOD = "IR"
DS = os.path.join(ROOT, "outputs", "ir_obb", "ds")
NAMES = ["solar_panel", "hotspot"]
ALL_TRAIN = False  # True：G01、G03 也放進訓練（產生測試集預測用），驗證仍用 G01、G03 只供監看


def set_mod(mod, all_train):
    """--mod EO：類別 solar_panel、crack，資料集與輸出放 outputs/eo_obb；--all：全部訓練集都拿來訓練"""
    global MOD, DS, NAMES, ALL_TRAIN
    MOD, ALL_TRAIN = mod, all_train
    sub = ("ir_obb" if mod == "IR" else "eo_obb") + ("_all" if all_train else "")
    DS = os.path.join(ROOT, "outputs", sub, "ds")
    NAMES = ["solar_panel", "hotspot"] if mod == "IR" else ["solar_panel", "crack"]


def quad(points):
    p = np.asarray(points, np.float32)
    if len(p) == 4:
        return p
    return cv2.boxPoints(cv2.minAreaRect(p))


def build(train_root):
    split = {}
    for name, f in (("train", "train_stems.txt"), ("val", "val_stems.txt")):
        with open(os.path.join(ROOT, "outputs", "val_split", f), encoding="utf-8") as fh:
            for s in fh.read().split():
                split[s] = name
    shutil.rmtree(DS, ignore_errors=True)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(DS, sub))
    n = {"train": 0, "val": 0}
    for fn in sorted(os.listdir(os.path.join(train_root, MOD, "label"))):
        stem = fn[:-5]
        sp = split.get(stem)
        if sp is None:
            continue
        for sp in (["train", "val"] if ALL_TRAIN and sp == "val" else [sp]):
            write_one(train_root, fn, stem, sp)
            n[sp] += 1
    with open(os.path.join(DS, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("path: {}\ntrain: images/train\nval: images/val\nnames:\n  0: {}\n  1: {}\n".format(DS.replace("\\", "/"), NAMES[0], NAMES[1]))
    print("{} 影像：訓練 {}、驗證 {} → {}".format(MOD, n["train"], n["val"], DS))


def write_one(train_root, fn, stem, sp):
    with open(os.path.join(train_root, MOD, "label", fn), encoding="utf-8") as f:
        d = json.load(f)
    W, H = d["imageWidth"], d["imageHeight"]
    lines = []
    for s in d["shapes"]:
        if s["label"] not in NAMES or len(s["points"]) < 3:
            continue
        q = quad(s["points"])
        q[:, 0] = np.clip(q[:, 0] / W, 0, 1)
        q[:, 1] = np.clip(q[:, 1] / H, 0, 1)
        lines.append("{} ".format(NAMES.index(s["label"])) + " ".join("{:.6f}".format(v) for v in q.ravel()))
    src = os.path.join(train_root, MOD, "image", stem + ".jpg")
    dst = os.path.join(DS, "images", sp, stem + ".jpg")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    with open(os.path.join(DS, "labels", sp, stem + ".txt"), "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def train(args):
    from ultralytics import YOLO
    model = YOLO("yolov8s-obb.pt")
    model.train(data=os.path.join(DS, "data.yaml"), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=2, device=0, project=os.path.join(os.path.dirname(DS), "runs"), name=args.name,
                exist_ok=True, seed=0, deterministic=False, hsv_h=0.0 if MOD == "IR" else 0.015,
                hsv_s=0.0 if MOD == "IR" else 0.5, hsv_v=0.3,
                degrees=10, fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, plots=False, verbose=False)


def predict(args):
    from ultralytics import YOLO
    model = YOLO(args.weights)
    out = {}
    names = sorted(f for f in os.listdir(args.source) if f.lower().endswith(".jpg"))
    for i in range(0, len(names), 16):
        batch = [os.path.join(args.source, f) for f in names[i:i + 16]]
        for f, r in zip(names[i:i + 16], model.predict(batch, imgsz=args.imgsz, conf=args.conf, iou=0.5,
                                                         agnostic_nms=False, max_det=500, verbose=False)):
            objs = []
            if r.obb is not None and len(r.obb):
                for c, pts, sc in zip(r.obb.cls.cpu().numpy(), r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.cpu().numpy()):
                    objs.append({"label": NAMES[int(c)], "conf": round(float(sc), 4),
                                 "points": [[float(x), float(y)] for x, y in pts]})
            out["{}/{}".format(args.keys_prefix, f)] = objs
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    n = sum(len(v) for v in out.values())
    h = sum(o["label"] == "hotspot" for v in out.values() for o in v)
    print("預測 {} 張、{} 個框（hotspot {}）→ {}".format(len(out), n, h, args.out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["data", "train", "predict"])
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="s1024")
    ap.add_argument("--weights")
    ap.add_argument("--source")
    ap.add_argument("--keys-prefix", default="test/IR/image")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out")
    ap.add_argument("--mod", choices=["IR", "EO"], default="IR")
    ap.add_argument("--all", action="store_true", help="G01、G03 也放進訓練（產生測試集預測用）")
    args = ap.parse_args()
    set_mod(args.mod, args.all)
    {"data": lambda: build(args.train_root), "train": lambda: train(args), "predict": lambda: predict(args)}[args.step]()


if __name__ == "__main__":
    main()
