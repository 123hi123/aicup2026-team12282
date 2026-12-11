# -*- coding: utf-8 -*-
"""亮點規則 v2：只有「偵測器也覺得可能是熱斑」且「末端亮點比鄰近模組亮」兩個條件同時成立，才改判 hotspot。

    python tools/spot_candidates.py --dets outputs/detections.json --ir-labels outputs/detect/test_IR/labels \
        --ir-dir outputs/test_IR_gray --out outputs/spot_v2/detections.json --conf-lo 0.10 --thr 3

v1（tools/spot_rule.py）只看亮點，任何 solar_panel 都可能被改判，在 Public 上總分降了 0.010（誤報多、reason 用固定句子）。
v2 的差別：
  1. 只考慮偵測器輸出過、但信心低於正式門檻（--conf-lo ～ 0.25）而被丟掉的 hotspot 候選框；
  2. 候選框要和某個 solar_panel 框 IoU ≥ 0.5，且該模組的亮點 z > --thr，才把那個 solar_panel 改成 hotspot；
  3. 改的是 detections.json（偵測結果），reason 之後交給 pipeline 的 submit 由成因模型產生，不用固定句子。
偵測器的 txt：每行 cls xc yc w h conf（0～1 比例座標）；類別順序 crack,hotspot,solar_panel（附的權重）。
"""
import argparse
import collections
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spot_rule import spot_z  # noqa: E402

HOTSPOT_CLS = 1
FORMAL_CONF = 0.25


def box_of(points):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def candidates(txt, W, H, lo):
    out = []
    if os.path.exists(txt):
        for line in open(txt, encoding="utf-8"):
            p = line.split()
            if len(p) >= 6 and int(p[0]) == HOTSPOT_CLS and lo <= float(p[5]) < FORMAL_CONF:
                xc, yc, w, h = (float(v) for v in p[1:5])
                out.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H, float(p[5])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", required=True)
    ap.add_argument("--ir-labels", required=True, help="detect.py 輸出的 IR labels 資料夾")
    ap.add_argument("--ir-dir", required=True, help="IR 灰階影像（測試集用 ir-norm 的輸出）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf-lo", type=float, default=0.10)
    ap.add_argument("--thr", type=float, default=3.0)
    args = ap.parse_args()
    with open(args.dets, encoding="utf-8") as f:
        dets = json.load(f)
    n = collections.Counter()
    for key, v in dets.items():
        if "/IR/" not in key:
            continue
        name = os.path.basename(key)
        cands = candidates(os.path.join(args.ir_labels, os.path.splitext(name)[0] + ".txt"), v["width"], v["height"], args.conf_lo)
        n["候選框"] += len(cands)
        if not cands:
            continue
        img = cv2.imread(os.path.join(args.ir_dir, name), cv2.IMREAD_GRAYSCALE)
        zs = spot_z(img, v["objects"])
        for c in cands:
            best, bi = 0.0, None
            for i, o in enumerate(v["objects"]):
                if o["label"] == "solar_panel":
                    s = iou(c[:4], box_of(o["points"]))
                    if s > best:
                        best, bi = s, i
            if bi is not None and best >= 0.5 and zs[bi] is not None and zs[bi] > args.thr:
                v["objects"][bi]["label"] = "hotspot"
                v["objects"][bi]["conf"] = round(c[4], 4)
                n["改判為 hotspot"] += 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dets, f, ensure_ascii=False)
    print("conf {}～{}、z > {}：{}".format(args.conf_lo, FORMAL_CONF, args.thr, dict(n)))


if __name__ == "__main__":
    main()
