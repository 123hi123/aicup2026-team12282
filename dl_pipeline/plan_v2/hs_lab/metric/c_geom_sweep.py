# -*- coding: utf-8 -*-
"""(c) Geometry sweeps on the TRAIN out-of-fold predictions.

For each domain (IR_gray, IR_pseudo = '#agc' view, EO) apply a transform to the polygons of ONE class only and
re-score that class with the exact metric:
    scale k about the area centroid        k in SCALES
    edge offset d px (mitre buffer)        d in OFFS
Reports the F1 curve overall and per group, plus the oracle 'sum r / sum s' decomposition.
CPU only, read-only.  Output: c_sweep.json (+ printed tables).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlib as M  # noqa: E402

SCALES = [0.90, 0.92, 0.94, 0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.08, 1.10, 1.12, 1.15]
OFFS = [-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4]

pred = json.load(open(os.path.join(M.PLAN2, "oof", "stage5_pred_cliff_safe.json"), encoding="utf-8"))
gt = {}
gt.update(M.load_train_gt("EO"))
gt.update(M.load_train_gt("IR"))
grp = M.groups()


def domain_of(uid):
    if uid.endswith("#agc"):
        return "IR_pseudo"
    return "EO" if "/EO/" in uid else "IR_gray"


def run(dom, cls, kind, val, size_lo=None, size_hi=None):
    """-> {group: [sum_r, n_gt, sum_s, n_pred]} for class `cls` with the transform applied to its predictions."""
    acc = {}
    for uid, pobjs in pred.items():
        if domain_of(uid) != dom:
            continue
        key = uid.split("#")[0]
        G = M.geoms_of(gt[key], cls)
        pts = [o["points"] for o in pobjs if o.get("label") == cls]
        if not G and not pts:
            continue
        P = []
        for p in pts:
            if kind == "scale":
                P.append(M.geom(M.scale_points(p, val)) if val != 1.0 else M.geom(p))
            else:
                P.append(M.offset_geom(M.geom(p), val))
        sr, ng, ss, npd = M.class_sums(P, G)
        a = acc.setdefault(grp[M.stem_of(uid)], [0.0, 0, 0.0, 0])
        a[0] += sr; a[1] += ng; a[2] += ss; a[3] += npd
    return acc


def tot(acc, groups=None):
    t = [0.0, 0, 0.0, 0]
    for g, a in acc.items():
        if groups is None or g in groups:
            for i in range(4):
                t[i] += a[i]
    return t


res = {}
for dom, classes in (("IR_gray", ("hotspot", "solar_panel")), ("IR_pseudo", ("hotspot", "solar_panel")),
                     ("EO", ("crack", "solar_panel"))):
    for cls in classes:
        for kind, vals in (("scale", SCALES), ("offset", OFFS)):
            tab = {}
            for v in vals:
                acc = run(dom, cls, kind, v)
                row = {"all": tot(acc)}
                for g in sorted(acc):
                    row[g] = acc[g]
                tab[str(v)] = row
            res[f"{dom}/{cls}/{kind}"] = tab
            base = "1.0" if kind == "scale" else "0"
            groups = [g for g in sorted(tab[base]) if g != "all" and tab[base][g][1] > 0]
            print(f"\n== {dom} / {cls} / {kind}: F1 of the class (transform applied to this class only)")
            print("   " + f"{kind:>7s} " + f"{'ALL':>8s} {'sum_r':>9s} {'sum_s':>9s} " + " ".join(f"{g:>7s}" for g in groups))
            best_v, best_f = None, -1
            for v in vals:
                t = tab[str(v)]["all"]
                f = M.f1_from(*t)[0]
                if f > best_f:
                    best_f, best_v = f, v
                print("   " + f"{v:7.2f} " + f"{f:8.5f} {t[0]:9.2f} {t[2]:9.2f} " +
                      " ".join(f"{M.f1_from(*tab[str(v)][g])[0]:7.4f}" for g in groups))
            f0 = M.f1_from(*tab[base]["all"])[0]
            print(f"   best {kind} = {best_v}  F1 {best_f:.5f}  (identity {f0:.5f}, gain {best_f - f0:+.5f})")
            # per-group optimum
            og = {}
            for g in groups:
                fs = [(M.f1_from(*tab[str(v)][g])[0], v) for v in vals]
                fb, vb = max(fs)
                og[g] = (vb, round(fb - M.f1_from(*tab[base][g])[0], 5))
            print("   per-group optimum (value, gain):", og)
json.dump(res, open(os.path.join(M.WS, "c_sweep.json"), "w"))
print("\nsaved c_sweep.json")
