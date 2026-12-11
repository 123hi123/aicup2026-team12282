# -*- coding: utf-8 -*-
"""偽彩色 IR 的熱斑全部換掉：改用模組內白點分數（peak）前 N 名。灰階 IR 與 EO 不動，框座標不動。

    python tools/color_replace.py --sub v6.json --n 300 --out v16.json

需要先跑 tools/color_blob.py test（outputs/color_blob/test_modules.csv，模組順序對應同一份 --sub）。
reason：同一張圖原本熱斑最常見的句子；沒有則用 FALLBACK（單點熱點型）。
"""
import argparse
import collections
import copy
import csv
import json

FALLBACK = "推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--csv", default="outputs/color_blob/test_modules.csv")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="peak", help="peak、white_k、combo，或 csv 中任一數值欄（例如 prob）")
    args = ap.parse_args()
    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if args.key == "combo":  # peak 與 white_k 的排名百分位取較高者（冷模組白點 + 熱模組白點）
        import numpy as np
        def pct(name):
            x = np.array([float(r[name]) if r[name] not in ("", "nan") else -np.inf for r in rows])
            return x.argsort().argsort() / len(x)
        c = np.maximum(pct("peak"), pct("white_k"))
        for r, v in zip(rows, c):
            r["combo"] = v
    elif args.key == "union":  # peak 前段（冷模組白點）與 mean(wpeak,wpeak_k) 前段（熱模組白點、接線盒）取聯集
        import numpy as np
        def pct2(x):
            return x.argsort().argsort() / len(x)
        def num(name):
            return np.array([float(r[name]) if r[name] not in ("", "nan") else -np.inf for r in rows])
        w = (pct2(num("wpeak")) + pct2(num("wpeak_k"))) / 2
        c = np.maximum(pct2(num("peak")), pct2(w))
        for r, v in zip(rows, c):
            r["union"] = v
    elif args.key.startswith("mean:"):  # 例如 mean:wpeak,wpeak_k → 各欄排名百分位的平均
        import numpy as np
        names = args.key[5:].split(",")
        acc = 0
        for name in names:
            x = np.array([float(r[name]) if r[name] not in ("", "nan") else -np.inf for r in rows])
            acc = acc + x.argsort().argsort() / len(x)
        for r, v in zip(rows, acc / len(names)):
            r[args.key] = v
    rows.sort(key=lambda r: -float(r[args.key]))
    top = {(r["stem"], int(r["i"])) for r in rows[: args.n]}
    stems = {r["stem"] for r in rows}
    out = copy.deepcopy(sub)
    n = collections.Counter()
    for s in stems:
        key = f"test/IR/image/{s}.jpg"
        objs = sub[key]
        rs = collections.Counter(o.get("reason") for o in objs if o["label"] == "hotspot" and o.get("reason"))
        reason = rs.most_common(1)[0][0] if rs else FALLBACK
        for i, o in enumerate(objs):
            want = (s, i) in top
            if o["label"] == "hotspot" and not want:
                out[key][i] = {"label": "solar_panel", "points": o["points"]}
                n["原熱斑改回正常"] += 1
            elif o["label"] == "hotspot" and want:
                n["原熱斑保留"] += 1
            elif want:
                out[key][i] = {"label": "hotspot", "points": o["points"], "reason": reason}
                n["正常改成熱斑"] += 1
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, allow_nan=False)
    print(f"前 {args.n}（{args.key} ≥ {float(rows[args.n - 1][args.key]):.3f}）：{dict(n)} → {args.out}")


if __name__ == "__main__":
    main()
