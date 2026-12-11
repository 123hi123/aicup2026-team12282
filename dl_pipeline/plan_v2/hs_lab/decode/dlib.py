# -*- coding: utf-8 -*-
"""Shared helpers for the decode lens (read-only on project data, CPU only)."""
import json
import os

import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
WS = f"{HOME}/aicup/plan_v2/hs_lab/decode"
V2 = f"{WS}/subs/v2"
V1 = f"{WS}/subs/v1"
OFFICIAL = f"{HOME}/aicup/plan_v1/submissions/sub_v0_official_baseline.json"
FINAL = f"{V2}/FINAL_private_sub_v2_crack12_tmhot.json"
REF = f"{V2}/sub_v2_cliff_safe.json"          # reference box family (identical boxes+order in all v2 cliff_safe-family files)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def color_keys():
    feats = pd.read_parquet(f"{HOME}/aicup/plan_v2/cache/v20/feats_test_official.parquet", columns=["key"])
    return set(feats["key"].unique())


def ir_keys(sub):
    return sorted(k for k in sub if "/IR/" in k)


def hs_set(sub, keys=None):
    """{(key, idx)} of hotspot objects."""
    out = set()
    for k in (keys if keys is not None else ir_keys(sub)):
        for i, o in enumerate(sub[k]):
            if o["label"] == "hotspot":
                out.add((k, i))
    return out


def poly_of(points):
    from shapely.geometry import Polygon, box
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p


def iou_matrix(polys_a, polys_b):
    """Dense IoU matrix using an STRtree for candidate pairs."""
    from shapely.strtree import STRtree
    m = np.zeros((len(polys_a), len(polys_b)), dtype=np.float32)
    if not polys_a or not polys_b:
        return m
    tree = STRtree(polys_b)
    for i, a in enumerate(polys_a):
        if a.is_empty or a.area <= 0:
            continue
        for j in tree.query(a):
            b = polys_b[int(j)]
            if b.is_empty or b.area <= 0:
                continue
            inter = a.intersection(b).area
            if inter <= 0:
                continue
            m[i, int(j)] = inter / (a.area + b.area - inter)
    return m


def greedy_match(m, thr=0.5):
    """One-to-one greedy matching by descending IoU. Returns {i: (j, iou)}."""
    out = {}
    if m.size == 0:
        return out
    ii, jj = np.nonzero(m >= thr)
    order = np.argsort(-m[ii, jj], kind="stable")
    used_i, used_j = set(), set()
    for o in order:
        i, j = int(ii[o]), int(jj[o])
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out[i] = (j, float(m[i, j]))
    return out
