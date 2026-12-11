# -*- coding: utf-8 -*-
"""Fast, shapely-based re-implementation of the official AIdea grader (kit README §5–§8).

Semantics identical to work/score.py (which passes all kit worked examples) but:
  * uses shapely 2.x like the platform (exact `o` term with union of other GTs),
  * decomposes into per-image sufficient statistics so it can run in parallel and be cached,
  * F1_TEXT takes a `sent_score(reason, cause) -> float` callable so OOF search can use a
    pre-computed BERTScore lookup table instead of running BERT every time.

API
  stats = image_stats(pred_objs, gt_objs)                     # per-image, per-class sums
  loc   = f1_tiou(pred, gt, workers=0)                          # {"F1_TIoU", "per_class"}
  txt   = f1_text(pred, gt, sent_score)                         # gt anomaly objs need "cause"
  full  = score_submission(pred, gt, sent_score=None, workers=0)
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def _geom(points):
    from shapely.geometry import Polygon, box
    if not points or len(points) < 2:
        return None, 0.0
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        g = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
    a = float(g.area) if g is not None else 0.0
    if a <= 0:
        return None, 0.0
    return g, a


def image_stats(pred_objs, gt_objs):
    """-> {cls: [sum_r, n_gt, sum_s, n_pred]} for one image."""
    from shapely import STRtree
    from shapely.ops import unary_union
    out = {}
    for c in CLASSES:
        gs = [o for o in gt_objs if o.get("label") == c]
        ps = [o for o in pred_objs if o.get("label") == c]
        st = [0.0, len(gs), 0.0, len(ps)]
        if not gs or not ps:
            out[c] = st
            continue
        G = [_geom(o.get("points")) for o in gs]
        P = [_geom(o.get("points")) for o in ps]
        g_valid = [i for i, (g, a) in enumerate(G) if g is not None]
        p_valid = [i for i, (g, a) in enumerate(P) if g is not None]
        if not g_valid or not p_valid:
            out[c] = st
            continue
        g_tree = STRtree([G[i][0] for i in g_valid])
        p_tree = STRtree([P[i][0] for i in p_valid])
        # intersection areas (sparse)
        inter = {}
        for jj, pi in enumerate(p_valid):
            pg = P[pi][0]
            for k in g_tree.query(pg, predicate="intersects"):
                gi = g_valid[int(k)]
                a = pg.intersection(G[gi][0]).area
                if a > 0:
                    inter[(gi, pi)] = a
        # step 1: recall
        by_g = {}
        for (gi, pi), a in inter.items():
            by_g.setdefault(gi, []).append((pi, a))
        for gi, lst in by_g.items():
            lst.sort(key=lambda t: t[0])                     # earlier prediction wins ties
            best_pi, best_a = lst[0]
            for pi, a in lst[1:]:
                if a > best_a:
                    best_pi, best_a = pi, a
            ga, pa = G[gi][1], P[best_pi][1]
            u = ga + pa - best_a
            st[0] += (best_a / u if u > 0 else 0.0) * (best_a / ga)
        # step 2: precision
        by_p = {}
        for (gi, pi), a in inter.items():
            by_p.setdefault(pi, []).append((gi, a))
        s_vals = {}
        assigned = {}
        for pi, lst in by_p.items():
            lst.sort(key=lambda t: t[0])                     # earlier GT wins ties
            best_gi, best_a = lst[0]
            for gi, a in lst[1:]:
                if a > best_a:
                    best_gi, best_a = gi, a
            pg, pa = P[pi]
            ga = G[best_gi][1]
            u = ga + pa - best_a
            iou = best_a / u if u > 0 else 0.0
            others = [G[gi][0] for gi, _ in lst if gi != best_gi]
            if others:
                ou = unary_union(others).difference(G[best_gi][0])
                o = min(1.0, max(0.0, pg.intersection(ou).area / pa))
            else:
                o = 0.0
            s_vals[pi] = iou * (1.0 - o)
            assigned[pi] = best_gi
        # step 3: duplicates -> keep highest s (ties: earlier prediction)
        keep = {}
        for pi in sorted(assigned):
            gi = assigned[pi]
            if gi not in keep or s_vals[pi] > s_vals[keep[gi]]:
                keep[gi] = pi
        kept = set(keep.values())
        st[2] = float(sum(v for pi, v in s_vals.items() if pi in kept))
        out[c] = st
    return out


def _stats_job(args):
    k, p, g = args
    return k, image_stats(p, g)


def all_image_stats(pred, gt, keys=None, workers=0):
    keys = sorted(set(gt) | set(pred)) if keys is None else list(keys)
    jobs = [(k, pred.get(k, []), gt.get(k, [])) for k in keys]
    if workers and workers > 1 and len(jobs) > 8:
        with ProcessPoolExecutor(workers) as ex:
            res = dict(ex.map(_stats_job, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
    else:
        res = dict(_stats_job(j) for j in jobs)
    return res


def aggregate(stats: dict, keys=None):
    keys = stats.keys() if keys is None else keys
    tot = {c: [0.0, 0, 0.0, 0] for c in CLASSES}
    for k in keys:
        for c in CLASSES:
            s = stats[k][c]
            for i in range(4):
                tot[c][i] += s[i]
    per = {}
    for c in CLASSES:
        sr, ng, ss, npd = tot[c]
        R = sr / ng if ng else 0.0
        P = ss / npd if npd else 0.0
        F = 2 * R * P / (R + P) if (R + P) > 0 else 0.0
        per[c] = {"F1_c": F, "R_c": R, "P_c": P, "n_gt": ng, "n_pred": npd}
    used = [c for c in CLASSES if per[c]["n_gt"] > 0 or per[c]["n_pred"] > 0]
    f1 = float(np.mean([per[c]["F1_c"] for c in used])) if used else 0.0
    return {"F1_TIoU": f1, "per_class": per, "classes_used": used}


def f1_tiou(pred, gt, keys=None, workers=0):
    return aggregate(all_image_stats(pred, gt, keys, workers))


# ----------------------------------------------------------------------------- matching / text
def match_anomalies(pred_row, gt_row):
    """[(gt_idx, pred_idx, iou)] same class, IoU>=0.5, greedy by IoU desc, ties by gt idx, pred idx."""
    pairs = []
    for c in ANOMALY:
        gs = [(i, _geom(o.get("points"))) for i, o in enumerate(gt_row) if o.get("label") == c]
        ps = [(i, _geom(o.get("points"))) for i, o in enumerate(pred_row) if o.get("label") == c]
        cand = []
        for gi, (gg, ga) in gs:
            if gg is None:
                continue
            for pi, (pg, pa) in ps:
                if pg is None:
                    continue
                i = gg.intersection(pg).area
                u = ga + pa - i
                v = i / u if u > 0 else 0.0
                if v >= 0.5:
                    cand.append((v, gi, pi))
        cand.sort(key=lambda t: (-t[0], t[1], t[2]))
        ug, up = set(), set()
        for v, gi, pi in cand:
            if gi in ug or pi in up:
                continue
            ug.add(gi); up.add(pi)
            pairs.append((gi, pi, v))
    return pairs


def f1_text(pred, gt, sent_score, keys=None):
    """gt anomaly objects must carry 'cause'. sent_score(reason_str, cause) -> float."""
    keys = sorted(gt) if keys is None else keys
    per = {}
    for k in keys:
        grows = gt.get(k, [])
        if not any(o.get("label") in ANOMALY for o in grows):
            continue
        prows = pred.get(k, [])
        matched = {gi: pi for gi, pi, _ in match_anomalies(prows, grows)}
        for gi, go in enumerate(grows):
            if go.get("label") not in ANOMALY:
                continue
            c = go.get("cause")
            d = per.setdefault(c, {"s": [], "n_gt": 0})
            d["n_gt"] += 1
            if gi not in matched:
                continue
            r = prows[matched[gi]].get("reason")
            if not isinstance(r, str) or not r.strip():
                d["s"].append(0.0)
                continue
            v = float(sent_score(r.strip(), c))
            d["s"].append(v if math.isfinite(v) else 0.0)
    if not per:
        return {"F1_TEXT": 0.0, "raw": 0.0, "per_cause": per, "why": "no anomaly GT"}
    m = {}
    for c, d in per.items():
        if not d["s"]:
            return {"F1_TEXT": 0.0, "raw": 0.0, "per_cause": _summ(per), "why": f"cause {c} unmatched"}
        m[c] = float(np.mean(d["s"]))
    if any(v <= 0 for v in m.values()):
        return {"F1_TEXT": 0.0, "raw": 0.0, "means": m, "per_cause": _summ(per), "why": "mean<=0"}
    raw = len(m) / sum(1.0 / v for v in m.values())
    return {"F1_TEXT": min(max((raw - 0.30) / 0.40, 0.0), 1.0), "raw": raw, "means": m,
            "per_cause": _summ(per)}


def _summ(per):
    return {c: {"n_gt": d["n_gt"], "n_matched": len(d["s"]),
                "mean_s": float(np.mean(d["s"])) if d["s"] else None} for c, d in per.items()}


def score_submission(pred, gt, sent_score=None, keys=None, workers=0):
    loc = f1_tiou(pred, gt, keys, workers)
    out = {"F1_TIoU": loc["F1_TIoU"], "per_class": loc["per_class"]}
    if sent_score is not None:
        t = f1_text(pred, gt, sent_score, keys)
        out.update({"F1_TEXT": t["F1_TEXT"], "text": t})
        out["score"] = 0.7 * loc["F1_TIoU"] + 0.3 * t["F1_TEXT"]
    return out


def _selftest():
    gt = {"img": [{"label": "crack", "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},
                  {"label": "crack", "points": [[20, 0], [30, 0], [30, 10], [20, 10]]}]}
    pred = {"img": [{"label": "crack", "points": [[0, 0], [10, 0], [10, 8], [0, 8]]},
                    {"label": "crack", "points": [[0, 0], [10, 0], [10, 5], [0, 5]]},
                    {"label": "crack", "points": [[5, 0], [30, 0], [30, 10], [5, 10]]}]}
    a = f1_tiou(pred, gt)["per_class"]["crack"]["F1_c"]
    pred["img"].append({"label": "crack", "points": [[0, 0], [5, 5], [10, 10]]})
    b = f1_tiou(pred, gt)["per_class"]["crack"]["F1_c"]
    ok = abs(a - 0.4346) < 5e-4 and abs(b - 0.364) < 5e-4
    print(f"fastscore selftest F1={a:.4f} (0.4346)  +invalid={b:.4f} (0.364)  ->",
          "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    _selftest()
