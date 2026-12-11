# -*- coding: utf-8 -*-
"""AdaBN（測試時重算 BatchNorm 統計量）：用測試 EO 影像重新估計每個 BN 層的 mean/var，不改任何權重，再做 4 視角翻轉預測。

    python tools/adabn_predict.py --weights <best.pt> --out outputs/eo_obb_all/test_tta_1600_adabn.json

只用測試影像本身的特徵統計（不用答案、不更新權重），概念同 ML09 講義「BN 測試時的 μ、σ」。
"""
import argparse
import glob
import os
import subprocess
import sys

import cv2
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    model = YOLO(a.weights)
    net = model.model.cuda()
    paths = sorted(glob.glob("data/test/EO/image/*.jpg"))
    bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats(); m.momentum = None  # 累積平均
    net.train()
    for p in net.parameters():
        p.requires_grad_(False)
    lb = LetterBox((a.imgsz, a.imgsz), auto=False)
    with torch.no_grad():
        for i, p in enumerate(paths):
            img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            for v in (img, img[:, ::-1], img[::-1], img[::-1, ::-1]):
                x = lb(image=np.ascontiguousarray(v))[:, :, ::-1].transpose(2, 0, 1)
                x = torch.from_numpy(np.ascontiguousarray(x)).float().div(255).unsqueeze(0).cuda()
                net(x)
    net.eval()
    tmp = os.path.splitext(a.out)[0] + "_w.pt"
    model.save(tmp) if hasattr(model, "save") else torch.save({"model": net}, tmp)
    print(f"AdaBN：{len(bns)} 個 BN 層、{len(paths)} 張 × 4 視角 → {tmp}", flush=True)
    subprocess.check_call([sys.executable, "tools/eo_crack_tta.py", "--weights", tmp, "--imgsz", str(a.imgsz), "--out", a.out])


if __name__ == "__main__":
    main()
