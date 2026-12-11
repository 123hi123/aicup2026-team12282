# -*- coding: utf-8 -*-
"""IR 熱斑與 EO 裂紋是不是同一片模組？（訓練集，用 eo_ir_align 的自動對齊）

    python tools/eo_ir_crack_link.py
"""
import csv
import os
import sys
from collections import Counter

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eo_ir_align import align, pg, read, shapes, warp_pts  # noqa: E402

ROOT = "data/train"


def main():
    with open("data/train_groups.csv", encoding="utf-8-sig") as f:
        g_of = {r["frame_id"]: r["group"] for r in csv.DictReader(f)}
    stems = sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, "IR", "label")))
    todo = [s for s in stems if shapes(os.path.join(ROOT, "IR", "label", s + ".json"), ("hotspot",))
            or shapes(os.path.join(ROOT, "EO", "label", s + ".json"), ("crack",))]
    c = Counter()
    for s in todo:
        g = g_of.get(s, "?")
        eo = read(os.path.join(ROOT, "EO", "image", s + ".jpg"))
        ir = read(os.path.join(ROOT, "IR", "image", s + ".jpg"), cv2.IMREAD_GRAYSCALE)
        cc, A, kind = align(eo, ir)
        if A is None:
            continue
        eom = [(x["label"], pg(x["points"])) for x in shapes(os.path.join(ROOT, "EO", "label", s + ".json"), ("solar_panel", "crack"))]
        irm = shapes(os.path.join(ROOT, "IR", "label", s + ".json"), ("solar_panel", "hotspot"))
        ious = []
        pairs = []
        for x in irm:
            p = pg(warp_pts(x["points"], A))
            best, lab = 0.0, None
            for l, q in eom:
                v = p.intersection(q).area / max(p.union(q).area, 1e-6)
                if v > best:
                    best, lab = v, l
            ious.append(best)
            pairs.append((x["label"], lab if best >= 0.5 else None))
        if sorted(ious)[len(ious) // 2] < 0.5:
            c[(g, "對齊不良")] += 1
            continue
        for ir_lab, eo_lab in pairs:
            c[(g, ir_lab, eo_lab)] += 1
    for g in sorted({k[0] for k in c}):
        print(f"\n{g}  對齊不良影像 {c.get((g, '對齊不良'), 0)}")
        for ir_lab in ("hotspot", "solar_panel"):
            n = {e: c.get((g, ir_lab, e), 0) for e in ("crack", "solar_panel", None)}
            tot = sum(n.values())
            if tot:
                print(f"  IR {ir_lab:11s} {tot:5d} 片 → EO 裂紋 {n['crack']:4d} ({n['crack']/tot:.1%})  EO 正常 {n['solar_panel']:5d}  對不上 {n[None]:4d}")


if __name__ == "__main__":
    main()
