# -*- coding: utf-8 -*-
"""把 EO 專用偵測器的 crack 併入提交檔（只動 EO；IR 不動）。

    python tools/add_eo_cracks.py --sub v20.json --pred eo_test_preds.json --conf 0.3 --out v22.json

每個預測 crack（conf >= --conf）：
  與既有 crack IoU >= 0.5 → 已有，跳過
  與既有 solar_panel IoU >= 0.5 → 改成 crack（用原本的框座標）
  都沒有 → 追加這個框
--replace：先把提交檔原有的 EO crack 全部改回 solar_panel（只保留新偵測器判的）。
"""
import argparse
import collections
import copy
import json

from shapely.geometry import Polygon, box

REASON = "模組板出現裂損，並非單純表層刮傷。"


def poly(points):
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def iou(a, b):
    i = a.intersection(b).area
    u = a.area + b.area - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reason", default=REASON)
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.pred, encoding="utf-8") as f:
        pred = json.load(f)
    out = copy.deepcopy(sub)
    n = collections.Counter()
    for key, objs in pred.items():
        if "/EO/" not in key:
            continue
        cur = out.setdefault(key, [])
        if args.replace:
            for i, o in enumerate(cur):
                if o["label"] == "crack":
                    cur[i] = {"label": "solar_panel", "points": o["points"]}
                    n["原裂紋改回正常"] += 1
        for p in objs:
            if p["label"] != "crack" or p.get("conf", 1) < args.conf:
                continue
            pp = poly(p["points"])
            if any(o["label"] == "crack" and iou(pp, poly(o["points"])) >= 0.5 for o in cur):
                n["已有，跳過"] += 1
                continue
            best, bi = 0.0, None
            for i, o in enumerate(cur):
                if o["label"] == "solar_panel":
                    v = iou(pp, poly(o["points"]))
                    if v > best:
                        best, bi = v, i
            if bi is not None and best >= 0.5:
                cur[bi] = {"label": "crack", "points": cur[bi]["points"], "reason": args.reason}
                n["面板改成裂紋"] += 1
            else:
                cur.append({"label": "crack", "points": p["points"], "reason": args.reason})
                n["直接追加"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    total = sum(o["label"] == "crack" for k, v in out.items() for o in v)
    print(dict(n), f"裂紋總數 {total} →", args.out)


if __name__ == "__main__":
    main()
