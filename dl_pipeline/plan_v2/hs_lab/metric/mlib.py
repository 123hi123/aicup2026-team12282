# -*- coding: utf-8 -*-
"""metric lens - shared helpers (read-only on project data; CPU only).

Scorer semantics = official kit README section 5 (identical to plan_v1/src/fastscore.py, which is the team's
verified implementation); this version additionally returns PER-OBJECT r(g) / s(p) so distributions can be studied.
"""
from __future__ import annotations

import json
import os

import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

HOME = os.path.expanduser("~")
DATA = os.path.join(HOME, "aicup", "shared_data")
PLAN2 = os.path.join(HOME, "aicup", "plan_v2")
WS = os.path.join(PLAN2, "hs_lab", "metric")
CLASSES = ("solar_panel", "hotspot", "crack")


# ----------------------------------------------------------------------------- data
def stems(split):
    d = os.path.join(DATA, split, "IR", "image")
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".jpg"))


def groups():
    out = {}
    with open(os.path.join(DATA, "supplement", "train_groups.csv"), encoding="utf-8") as f:
        for ln in f.read().splitlines()[1:]:
            if ln.strip():
                a, b = ln.strip().split(",")
                out[a] = b
    return out


def load_train_gt(mod):
    """{key: [{label, points, reason}]} for one modality of train."""
    out = {}
    for s in stems("train"):
        p = os.path.join(DATA, "train", mod, "label", s + ".json")
        d = json.load(open(p, encoding="utf-8"))
        out[f"train/{mod}/image/{s}.jpg"] = [
            {"label": o["label"], "points": [[float(x), float(y)] for x, y in o["points"]],
             "reason": o.get("reason"), "shape_type": o.get("shape_type")} for o in d.get("shapes", [])]
    return out


def stem_of(key):
    return os.path.splitext(os.path.basename(key.split("#")[0]))[0]


# ----------------------------------------------------------------------------- geometry
def geom(points):
    """kit 3.1: 2 points = axis-aligned rectangle; invalid polygons repaired with buffer(0); area 0 -> None."""
    if not points or len(points) < 2:
        return None
    pts = [(float(p[0]), float(p[1])) for p in points]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        g = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    else:
        g = Polygon(pts)
        if not g.is_valid:
            g = g.buffer(0)
    if g is None or g.is_empty or g.area <= 0:
        return None
    return g


def scale_points(points, k):
    """Scale a polygon about its AREA centroid by linear factor k."""
    g = geom(points)
    pts = np.asarray(points if len(points) > 2 else
                     [[min(points[0][0], points[1][0]), min(points[0][1], points[1][1])],
                      [max(points[0][0], points[1][0]), min(points[0][1], points[1][1])],
                      [max(points[0][0], points[1][0]), max(points[0][1], points[1][1])],
                      [min(points[0][0], points[1][0]), max(points[0][1], points[1][1])]], dtype=np.float64)
    c = np.array([g.centroid.x, g.centroid.y]) if g is not None else pts.mean(axis=0)
    return (c[None] + k * (pts - c[None])).tolist()


def offset_geom(g, d):
    """Move every edge outward by d px (mitre joins keep the corners sharp). d < 0 erodes; a polygon that vanishes
    returns None."""
    if g is None or d == 0:
        return g
    h = g.buffer(d, join_style=2, mitre_limit=10.0)
    if h.is_empty or h.area <= 0:
        return None
    if h.geom_type == "MultiPolygon":
        h = max(h.geoms, key=lambda q: q.area)
    return h


# ----------------------------------------------------------------------------- scorer with per-object detail
def class_detail(P, G):
    """P, G: lists of shapely geoms (None = invalid polygon) of ONE class in ONE image.
    -> (r, r_pi, r_iou, r_cov, s, s_gi, s_iou, s_o, kept)
       r[g]      recall score of GT g                     r_pi[g]  index of the prediction used (-1 none)
       r_iou[g]  IoU with that prediction                 r_cov[g] intersection / area(g)
       s[p]      precision score AFTER the duplicate rule s_gi[p]  GT picked by p (-1 none)
       s_iou[p]  IoU with that GT                         s_o[p]   o term
       kept[p]   False when zeroed by the duplicate rule
    """
    ng, npd = len(G), len(P)
    r = np.zeros(ng); r_pi = -np.ones(ng, int); r_iou = np.zeros(ng); r_cov = np.zeros(ng)
    s = np.zeros(npd); s_gi = -np.ones(npd, int); s_iou = np.zeros(npd); s_o = np.zeros(npd)
    kept = np.ones(npd, bool)
    gv = [i for i, g in enumerate(G) if g is not None]
    pv = [i for i, g in enumerate(P) if g is not None]
    if not gv or not pv:
        return r, r_pi, r_iou, r_cov, s, s_gi, s_iou, s_o, kept
    tree = STRtree([G[i] for i in gv])
    inter = {}
    for pi in pv:
        pg = P[pi]
        for k in tree.query(pg, predicate="intersects"):
            gi = gv[int(k)]
            a = pg.intersection(G[gi]).area
            if a > 0:
                inter[(gi, pi)] = a
    by_g, by_p = {}, {}
    for (gi, pi), a in inter.items():
        by_g.setdefault(gi, []).append((pi, a))
        by_p.setdefault(pi, []).append((gi, a))
    for gi, lst in by_g.items():
        lst.sort(key=lambda t: t[0])
        bp, ba = lst[0]
        for pi, a in lst[1:]:
            if a > ba:
                bp, ba = pi, a
        ga, pa = G[gi].area, P[bp].area
        u = ga + pa - ba
        iou = ba / u if u > 0 else 0.0
        r[gi] = iou * ba / ga; r_pi[gi] = bp; r_iou[gi] = iou; r_cov[gi] = ba / ga
    for pi, lst in by_p.items():
        lst.sort(key=lambda t: t[0])
        bg, ba = lst[0]
        for gi, a in lst[1:]:
            if a > ba:
                bg, ba = gi, a
        pg = P[pi]; pa = pg.area; ga = G[bg].area
        u = ga + pa - ba
        iou = ba / u if u > 0 else 0.0
        others = [G[gi] for gi, _ in lst if gi != bg]
        if others:
            ou = unary_union(others).difference(G[bg])
            o = min(1.0, max(0.0, pg.intersection(ou).area / pa))
        else:
            o = 0.0
        s[pi] = iou * (1.0 - o); s_gi[pi] = bg; s_iou[pi] = iou; s_o[pi] = o
    keep = {}
    for pi in range(npd):
        gi = s_gi[pi]
        if gi < 0:
            continue
        if gi not in keep or s[pi] > s[keep[gi]]:
            keep[gi] = pi
    kset = set(keep.values())
    for pi in range(npd):
        if s_gi[pi] >= 0 and pi not in kset:
            kept[pi] = False
            s[pi] = 0.0
    return r, r_pi, r_iou, r_cov, s, s_gi, s_iou, s_o, kept


def class_sums(P, G):
    d = class_detail(P, G)
    return float(d[0].sum()), len(G), float(d[4].sum()), len(P)


def f1_from(sr, ng, ss, npd):
    R = sr / ng if ng else 0.0
    Pp = ss / npd if npd else 0.0
    return (2 * R * Pp / (R + Pp) if (R + Pp) > 0 else 0.0), R, Pp


def geoms_of(objs, label):
    return [geom(o["points"]) for o in objs if o.get("label") == label]
