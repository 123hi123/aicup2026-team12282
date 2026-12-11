# -*- coding: utf-8 -*-
"""本地評分：在 make_val_split.py 切出的驗證集上，依官方 evaluation kit README 第 5～8 節計算 Score。

    python tools/local_score.py --gt outputs/val_split/gt.json --refs outputs/val_split/refs.json \
        --pred outputs/val_run/submission.json

    Score = 0.7 × F1_TIoU + 0.3 × F1_TEXT

F1_TIoU 與 kit 的公式相同；F1_TEXT 的公式相同，但官方成因類別與參考描述不公開，分數只能當參考：
  - F1_TIoU：同影像、同類別才比較，多邊形用 shapely 計算。r(g) = IoU × (交集 / g 面積)，對象是交集面積最大的預測；
    s(p) = IoU × (1 − o)，對象是交集面積最大的標註，o 是 p 落在其他同類別標註內的比例。
    多個預測對到同一個標註時只保留最高分，其餘記 0 但仍計入分母。三類 F1 取平均（某類標註與預測都沒有時不計入平均）。
  - F1_TEXT：異常框與標註一對一配對（同類別、IoU ≥ 0.5，依 IoU 由高到低貪婪配對）。成因類別用 approx_group() 近似，
    參考描述用 refs.json（只含 train 部分的句子，不含驗證集自己的答案）；reason 對該類別每一句參考算 rescale 後的
    BERTScore F1（bert-base-chinese、第 8 層），取最高值。先在類別內平均，再跨類別取調和平均得 raw，
    F1_TEXT = clip((raw − 0.30) / 0.40, 0, 1)。驗證集出現的成因類別只要有一個完全沒配對到或平均 ≤ 0，F1_TEXT = 0。

--pred 的 key 只看「模態 + 檔名（不含副檔名）」，所以 pipeline.py 以 --test-root outputs/val_split 跑出來的
test/EO/image/... 也能直接對到 gt.json 的 train/EO/image/...。
"""
import argparse
import collections
import json
import math
import os
import sys

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reason"))
from common import ANOMALY, CLASSES, approx_group, mod_of  # noqa: E402


def norm_key(k):
    return mod_of(k), os.path.splitext(os.path.basename(k))[0]


def to_poly(points):
    """kit 第 3.1 節：2 點是對角矩形；不合法的多邊形用 buffer(0) 修復；面積 0 是無效多邊形，回傳 None。"""
    if len(points) == 2:
        (x0, y0), (x1, y1) = points
        p = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        p = Polygon(points)
        if not p.is_valid:
            p = p.buffer(0)
    return p if p.area > 0 else None


def load(path):
    """讀 submission（key → [物件]）或 gt／detections（key → {objects: [...]}），回傳 {(mod, stem): [物件]}。"""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for k, v in d.items():
        objs = v["objects"] if isinstance(v, dict) else v
        out[norm_key(k)] = [dict(o, poly=to_poly(o["points"])) for o in objs if o.get("label") in CLASSES]
    return out


def inter_area(a, b):
    return a.intersection(b).area if a is not None and b is not None else 0.0


def iou(a, b):
    inter = inter_area(a, b)
    return inter / (a.area + b.area - inter) if inter > 0 else 0.0


def f1(sum_s, sum_r, n_pred, n_gt):
    p = sum_s / n_pred if n_pred else 0.0
    r = sum_r / n_gt if n_gt else 0.0
    return (2 * p * r / (p + r) if p + r else 0.0), p, r


def score_image(g, p):
    """kit 第 5 節第 1～3 步：g、p 是同影像同類別的多邊形（p 可能有 None），回傳 (Σs(p), Σr(g))"""
    inter = [[inter_area(a, b) for b in p] for a in g]
    sum_r = 0.0
    for i, a in enumerate(g):
        j = max(range(len(p)), key=lambda k: inter[i][k])  # 同分時 max 取較前面的，和 kit 相同
        if inter[i][j] > 0:
            sum_r += iou(a, p[j]) * inter[i][j] / a.area
    best = {}  # 標註 index → 對到它的最高 s(p)
    for j, b in enumerate(p):
        i = max(range(len(g)), key=lambda k: inter[k][j])
        if inter[i][j] <= 0:
            continue
        others = [x for k, x in enumerate(g) if k != i and x is not None]
        o = b.intersection(unary_union(others)).difference(g[i]).area / b.area if others else 0.0
        best[i] = max(best.get(i, 0.0), iou(b, g[i]) * (1 - o))
    return sum(best.values()), sum_r


def score_tiou(gt, pred):
    """回傳 (平均 F1, {類別: (F1, P, R, 預測數, 標註數)})"""
    acc = {c: [0.0, 0.0, 0, 0] for c in CLASSES}  # Σs(p)、Σr(g)、預測數、標註數
    for key, gobjs in gt.items():
        pobjs = pred.get(key, [])
        for c in CLASSES:
            g = [o["poly"] for o in gobjs if o["label"] == c]
            p = [o["poly"] for o in pobjs if o["label"] == c]
            acc[c][2] += len(p)
            acc[c][3] += len(g)
            if g and p:
                s, r = score_image(g, p)
                acc[c][0] += s
                acc[c][1] += r
    per = {c: f1(*acc[c]) + (acc[c][2], acc[c][3]) for c in CLASSES}
    used = [per[c][0] for c in CLASSES if acc[c][2] or acc[c][3]]
    return (sum(used) / len(used) if used else 0.0), per


def match_anomalies(gt, pred, thr=0.5):
    """一對一配對異常框，回傳 [(標註物件, 預測物件)]"""
    pairs = []
    for key, gobjs in gt.items():
        pobjs = pred.get(key, [])
        for c in ANOMALY:
            g = [o for o in gobjs if o["label"] == c]
            p = [o for o in pobjs if o["label"] == c]
            cand = sorted(((-iou(a["poly"], b["poly"]), i, j) for i, a in enumerate(g) for j, b in enumerate(p)))
            ug, up = set(), set()
            for v, i, j in cand:
                if -v < thr:
                    break
                if i in ug or j in up:
                    continue
                ug.add(i)
                up.add(j)
                pairs.append((g[i], p[j]))
    return pairs


class CharF1:
    """不用 GPU 的粗略替代指標：字元多重集合的 F1。只適合快速比較，數值和 BERTScore 不同。"""

    def best(self, cand, refs):
        if not cand:
            return 0.0
        cc = collections.Counter(cand)
        out = 0.0
        for r in refs:
            rc = collections.Counter(r)
            ov = sum((cc & rc).values())
            if ov:
                p, q = ov / len(cand), ov / len(r)
                out = max(out, 2 * p * q / (p + q))
        return out


class BERTScore:
    """kit 第 7.3 節的設定：bert_score 套件、bert-base-chinese、第 8 層、不用 IDF、內建中文 baseline rescale，取 F1。"""

    def __init__(self, device):
        from bert_score import BERTScorer
        self.scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                                 rescale_with_baseline=True, device=device)
        self.cache = {}

    def best(self, cand, refs):
        if not cand:
            return 0.0
        key = (cand, tuple(refs))
        if key not in self.cache:
            s = self.scorer.score([cand], [list(refs)], batch_size=64)[2].item()
            self.cache[key] = s if math.isfinite(s) else 0.0
        return self.cache[key]


def score_text(gt, pred, refs, metric):
    """回傳 (F1_TEXT, raw, {成因類別: (平均分, 配對數, 驗證集筆數)})"""
    total = collections.Counter(approx_group(o["label"], o.get("reason")) for objs in gt.values()
                                for o in objs if o["label"] in ANOMALY and o.get("reason"))
    scores = collections.defaultdict(list)
    for g, p in match_anomalies(gt, pred):
        if not g.get("reason"):
            continue
        c = approx_group(g["label"], g["reason"])
        r = (p.get("reason") or "").strip()
        if c not in refs:
            print("警告：refs.json 沒有成因類別 {}，這筆記 0".format(c))
        scores[c].append(metric.best(r, refs.get(c, [])) if r else 0.0)
    per = {c: ((sum(scores[c]) / len(scores[c])) if scores[c] else 0.0, len(scores[c]), total[c]) for c in total}
    means = [per[c][0] for c in total]
    if not means or any(per[c][1] == 0 for c in total) or any(m <= 0 for m in means):
        raw = 0.0
    else:
        raw = len(means) / sum(1 / m for m in means)
    return min(1.0, max(0.0, (raw - 0.30) / 0.40)), raw, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="outputs/val_split/gt.json")
    ap.add_argument("--refs", default="outputs/val_split/refs.json")
    ap.add_argument("--pred", required=True, help="submission.json（或 detections.json，只算定位）")
    ap.add_argument("--text-metric", choices=["bertscore", "charf1", "none"], default="bertscore",
                    help="charf1 是不用 GPU 的粗略替代；none 只算定位")
    ap.add_argument("--device", default=None, help="預設有 GPU 就用 cuda")
    ap.add_argument("--out", help="把結果另存成 json")
    args = ap.parse_args()

    gt, pred = load(args.gt), load(args.pred)
    hit = sum(1 for k in gt if k in pred)
    extra = sum(1 for k in pred if k not in gt)
    print("驗證影像 {} 張，預測檔對到 {} 張{}".format(len(gt), hit, "；另有 {} 張不在驗證集，忽略".format(extra) if extra else ""))
    if hit == 0:
        sys.exit("預測檔沒有任何一張對到驗證集，請確認是用 outputs/val_split 當 --test-root 跑出來的")

    det, per_cls = score_tiou(gt, pred)
    print("\n[定位] F1_TIoU = {:.4f}".format(det))
    for c in CLASSES:
        f, p, r, n_p, n_g = per_cls[c]
        print("  {:<12} F1 {:.4f}  P {:.4f}  R {:.4f}  預測 {:6d}  標註 {:6d}".format(c, f, p, r, n_p, n_g))

    result = {"F1_TIoU": det, "per_class": {c: dict(zip(("F1", "P", "R", "n_pred", "n_gt"), v))
                                            for c, v in per_cls.items()}}
    if args.text_metric == "none":
        print("\n（未計算 F1_TEXT）Score 只含定位部分：0.7 × F1_TIoU = {:.4f}".format(0.7 * det))
        result["Score_det_only"] = 0.7 * det
    else:
        with open(args.refs, encoding="utf-8") as f:
            refs = json.load(f)
        if args.text_metric == "charf1":
            metric = CharF1()
        else:
            import torch
            metric = BERTScore(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        text, raw, per_cause = score_text(gt, pred, refs, metric)
        print("\n[成因文字] F1_TEXT = {:.4f}（raw 調和平均 {:.4f}，指標 {}）".format(text, raw, args.text_metric))
        for c, (m, n, t) in sorted(per_cause.items()):
            flag = "  ← 沒有配對到，F1_TEXT 會是 0" if n == 0 else ""
            print("  {:<24} 平均 {:.4f}  配對 {:4d} / 驗證集 {:4d}{}".format(c, m, n, t, flag))
        score = 0.7 * det + 0.3 * text
        print("\nScore = 0.7 × {:.4f} + 0.3 × {:.4f} = {:.4f}".format(det, text, score))
        result.update({"F1_TEXT": text, "raw": raw, "Score": score, "metric": args.text_metric,
                       "per_cause": {c: dict(zip(("mean", "n_matched", "n_gt"), v)) for c, v in per_cause.items()}})
    print("（本地分數，不是官方分數；F1_TEXT 用的是近似成因類別與自備參考描述）")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
