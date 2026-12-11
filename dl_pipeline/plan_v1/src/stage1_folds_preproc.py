# -*- coding: utf-8 -*-
"""Stage 1 (PLAN.md 四, strategies 1 & 6): fixed 5-fold split + mask-aware preprocessing caches.

    python src/stage1_folds_preproc.py                      # everything (resumable)
    python src/stage1_folds_preproc.py --steps folds        # only (re)build folds if missing
    python src/stage1_folds_preproc.py --steps images --force

Steps
  folds    shift-tolerant EO+IR thumbnail distance inside each train group -> never-split units
           (complete linkage @scene_unit_thr + single-link merge of near-identical frames @scene_dup_thr)
           and coarser scene segments (@scene_cluster_thr) -> stratified multi-objective balancer over
           units (images, crack/hotspot GTs, rare groups G03/G04/G07, cause proxies, reason strings;
           hard: every fold has crack AND hotspot GTs) with a penalty on same-scene links cut by fold
           boundaries -> splits/folds_v1.{json,csv}, diagnostics/folds_v1_report.json,
           stage1_vis/scene_*.png
  images   train+test x EO+IR: cleaned masks (cache/masks), EO glare-norm (cache/eo_glare_norm),
           IR inverted gray (cache/ir_gray), IR thermal 3ch (cache/ir_thermal_norm),
           cache/ir_palette_info.json, cache/stage1_image_stats.parquet (+ GT-union IoU on train,
           crack-edge / glare gradient check on EO)
  profile  diagnostics/train_vs_test_profile.json (split x modality statistics, palette histogram,
           Mahalanobis-unusual test images, colormap round-trip accuracy on train IR)
  vis      diagnostics/stage1_vis/*.png before/after sheets (EO glare, crack crops, IR palettes, LUTs,
           synthetic glare and colormap augmentation examples)

Config keys read (configs/v1.yaml `stage1:`, defaults in brackets; * = not in v1.yaml yet):
  black_thr, mask_open, mask_min_area, mask_fill_holes* [0], eo_glare.*, ir_thermal.*,
  scene_cluster_thr [0.12], scene_unit_thr* [0.06], scene_dup_thr* [0.02], scene_leak_weight* [3.0],
  scene_shift* [3], fold_restarts* [48]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import preproc as P  # noqa: E402

STAGE = "STAGE_1"
VIS = C.DIAG / "stage1_vis"
RARE_GROUPS = ("G03", "G04", "G07")
THUMB = {"EO": (64, 36), "IR": (40, 32)}            # (w, h) cells: EO 30 px, IR 16 px per cell
STATS_PATH = C.CACHE / "stage1_image_stats.parquet"
PALETTE_INFO = C.CACHE / "ir_palette_info.json"
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 3]


def s1() -> dict:
    """Effective stage1 config (yaml + preproc defaults) incl. the new keys used here."""
    p = P.stage1_params()
    p.setdefault("scene_cluster_thr", 0.12)   # scene radius: frame pairs closer than this are "same scene"
    p.setdefault("scene_unit_thr", 0.06)      # complete-linkage diameter of the never-split fold units
    p.setdefault("scene_dup_thr", 0.02)       # single-link merge of (near-)identical frames into one unit
    p.setdefault("scene_leak_weight", 3.0)    # balancer weight of the cut same-scene link mass (swept 0/3/8/20)
    p.setdefault("scene_shift", 3)
    p.setdefault("fold_restarts", 48)
    return p


def ir_gray_path(split: str, stem: str) -> Path:
    return C.CACHE / "ir_gray" / split / f"{stem}.png"


def imwrite_atomic(path: Path, img: np.ndarray, rgb: bool = True):
    """Lossless PNG write via tmp file + rename (an interrupted run never leaves a truncated PNG)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    arr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if (rgb and img.ndim == 3) else img
    if not cv2.imwrite(str(tmp), arr, PNG_PARAMS):
        raise IOError(tmp)
    os.replace(tmp, path)


def _pool(workers: int):
    return ProcessPoolExecutor(max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,))


# ============================================================================ train table
def cause_proxy(label: str, reason: str | None) -> str:
    """Keyword cause groups (same rules as official_baseline/reason/common.py::approx_group);
    only a stratification proxy for the hidden official cause categories."""
    r = reason or ""
    if label == "crack":
        if re.search("衝擊|撞擊|外力|外物", r):
            return "crack/外力撞擊"
        if re.search("導電|電流|電性", r):
            return "crack/破裂影響導電"
        return "crack/表層局部破損"
    if re.search("旁路|電池串|整串", r):
        return "hotspot/旁路二極體或電池串"
    if re.search("模組板|破裂|破損|龜裂|碎裂|裂損", r):
        return "hotspot/模組板破裂"
    if re.search("隱裂|電性|微裂|接觸|內部", r):
        return "hotspot/隱裂或電性異常"
    if re.search("裂紋", r):
        return "hotspot/電池片裂紋"
    return "hotspot/其他"


def train_table() -> list:
    """Per train stem: group + GT counts + anomaly reasons / cause proxies."""
    G = C.groups()
    gt = C.load_gt()
    rows = []
    for s in C.stems("train"):
        eo = gt[C.key_of("train", "EO", s)]
        ir = gt[C.key_of("train", "IR", s)]
        anom = [(o["label"], o.get("reason") or "") for o in eo + ir if o["label"] in ("crack", "hotspot")]
        rows.append({
            "stem": s, "group": G[s],
            "n_panel_eo": sum(o["label"] == "solar_panel" for o in eo),
            "n_crack": sum(o["label"] == "crack" for o in eo),
            "n_panel_ir": sum(o["label"] == "solar_panel" for o in ir),
            "n_hotspot": sum(o["label"] == "hotspot" for o in ir),
            "reasons": [f"{lb}|{r}" for lb, r in anom],
            "causes": [cause_proxy(lb, r) for lb, r in anom],
        })
    return rows


# ============================================================================ scenes
def _thumb(stem: str) -> dict:
    out = {}
    for mod, (w, h) in THUMB.items():
        rgb = C.read_rgb(C.raw_path("train", mod, stem))
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        m = (rgb.max(axis=2) > C.BLACK_THR).astype(np.float32)
        out[mod] = np.stack([cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA),
                             cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)])
    return out


def _shift(A: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate the last two axes by (dy, dx) cells with zero (= black canvas) padding."""
    out = np.zeros_like(A)
    h, w = A.shape[-2:]
    out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        A[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def _shift_dist_row(args):
    """min over dx of mean-abs distance between A and A shifted by (dy, dx); gray & mask averaged."""
    from scipy.spatial.distance import cdist
    A, dy, S = args
    n, _, h, w = A.shape
    flat = A.reshape(n, 2, -1)
    best = np.full((n, n), np.inf, np.float64)
    for dx in range(-S, S + 1):
        B = _shift(A, dy, dx).reshape(n, 2, -1)
        d = (cdist(flat[:, 0], B[:, 0], "cityblock") + cdist(flat[:, 1], B[:, 1], "cityblock")) / (2 * h * w)
        np.minimum(best, d, out=best)
    return best


def scene_distances(thumbs: list, idx: np.ndarray, S: int, ex) -> np.ndarray:
    """Shift-tolerant (+-S cells) near-duplicate distance between frames of one group:
    D = mean over modalities of min_shift mean|thumb_a - shift(thumb_b)| over (gray, fg-mask)."""
    Ds = []
    for mod in ("EO", "IR"):
        A = np.stack([thumbs[i][mod] for i in idx]).astype(np.float32)
        parts = list(ex.map(_shift_dist_row, [(A, dy, S) for dy in range(-S, S + 1)]))
        D = np.minimum.reduce(parts)
        Ds.append(np.minimum(D, D.T))
    D = 0.5 * (Ds[0] + Ds[1])
    np.fill_diagonal(D, 0.0)
    return D


def cluster_scenes(D: np.ndarray, thr: float, dup_thr: float) -> np.ndarray:
    """Complete-linkage clusters (diameter <= thr) united with single-link components at dup_thr
    (complete linkage alone may separate two obvious duplicates).  Returns labels 0..k-1."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    n = len(D)
    if n == 1:
        return np.zeros(1, int)
    lab = fcluster(linkage(squareform(D, checks=False), "complete"), thr, "distance") - 1
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for i, l in enumerate(lab):                    # same complete-linkage cluster
        if l in first:
            parent[find(i)] = find(first[l])
        else:
            first[l] = i
    ii, jj = np.nonzero(np.triu(D < dup_thr, 1))   # obvious duplicates
    for i, j in zip(ii, jj):
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([remap[r] for r in roots])


# ============================================================================ fold balancer
class FoldObjective:
    """Weighted relative squared deviation of per-fold totals from total/F + hard-constraint penalties."""

    def __init__(self, U: np.ndarray, cols: list, F: int):
        self.U, self.cols, self.F = U, cols, F
        T = U.sum(0)
        self.target = T / F
        self.scale = np.maximum(self.target, 1.0)
        w = np.zeros(len(cols))
        n_grp = sum(c.startswith("grp:") for c in cols)
        n_rsn = max(1, sum(c.startswith("reason:") for c in cols))
        n_cau = max(1, sum(c.startswith("cause:") for c in cols))
        base = {"img": 4.0, "crack": 3.0, "hotspot": 3.0, "crack_img": 1.0, "hot_img": 1.0,
                "panel_eo": 0.5, "panel_ir": 0.5}
        for k, c in enumerate(cols):
            if c in base:
                w[k] = base[c]
            elif c.startswith("grp:"):
                w[k] = (3.0 if c[4:] in RARE_GROUPS else 1.0) * 2.0 / n_grp
            elif c.startswith("grpanom:"):
                w[k] = 1.0
            elif c.startswith("cause:"):
                w[k] = 2.0 / n_cau
            elif c.startswith("reason:"):
                w[k] = 2.0 / n_rsn
        self.w = w
        self.k_crack, self.k_hot = cols.index("crack"), cols.index("hotspot")
        # presence constraints: rare groups and cause proxies that live in >= F distinct units
        units_with = (U > 0).sum(0)
        self.presence = np.array([k for k, c in enumerate(cols)
                                  if (c.startswith("grp:") and c[4:] in RARE_GROUPS or c.startswith("cause:"))
                                  and units_with[k] >= F], dtype=int)

    def __call__(self, S: np.ndarray) -> float:
        dev = (S - self.target) / self.scale
        c = float((dev * dev * self.w).sum()) / self.F
        c += 100.0 * float((S[:, self.k_crack] <= 0).sum() + (S[:, self.k_hot] <= 0).sum())
        if len(self.presence):
            c += 5.0 * float((S[:, self.presence] <= 0).sum())
        return c


def _optimize_once(args):
    """One restart: greedy assignment in randomly perturbed size order, then move / swap hill climbing.

    Cost = FoldObjective(S) + leak_w * cut / total, where cut is the near-duplicate link mass between
    units placed in different folds (L[u,v] = sum over frame pairs of (1 - D/scene_cluster_thr)^2).
    A[u, f] = link mass between unit u and the units currently in fold f (kept incrementally)."""
    U, cols, F, seed, L, leak_w = args
    obj = FoldObjective(U, cols, F)
    rng = np.random.default_rng(seed)
    n = len(U)
    lw = leak_w / max(L.sum() / 2.0, 1e-9)
    A = np.zeros((n, F))
    size = U[:, cols.index("img")] + 20 * U[:, cols.index("crack_img")] + 20 * U[:, cols.index("hot_img")]
    order = np.argsort(-(size * rng.uniform(0.6, 1.4, n)))
    a = -np.ones(n, int)
    S = np.zeros((F, U.shape[1]))
    cut = 0.0
    for i in order:
        best, bf = np.inf, 0
        assigned = A[i].sum()
        for f in rng.permutation(F):
            S[f] += U[i]
            c = obj(S) + lw * (cut + assigned - A[i, f])
            S[f] -= U[i]
            if c < best:
                best, bf = c, f
        cut += assigned - A[i, bf]
        a[i] = bf
        S[bf] += U[i]
        A[:, bf] += L[:, i]
    bal = obj(S)
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(n):                       # single moves
            f0 = a[i]
            for g in range(F):
                if g == f0:
                    continue
                dcut = A[i, f0] - A[i, g]
                S[f0] -= U[i]; S[g] += U[i]
                b = obj(S)
                if b + lw * (cut + dcut) < bal + lw * cut - 1e-12:
                    bal, cut, improved = b, cut + dcut, True
                    A[:, f0] -= L[:, i]; A[:, g] += L[:, i]
                    a[i], f0 = g, g
                else:
                    S[g] -= U[i]; S[f0] += U[i]
        for i in rng.permutation(n):                       # pairwise swaps
            for j in range(n):
                fi, fj = a[i], a[j]
                if fi == fj:
                    continue
                dcut = A[i, fi] - A[i, fj] + A[j, fj] - A[j, fi] + 2.0 * L[i, j]
                d = U[j] - U[i]
                S[fi] += d; S[fj] -= d
                b = obj(S)
                if b + lw * (cut + dcut) < bal + lw * cut - 1e-12:
                    bal, cut, improved = b, cut + dcut, True
                    dl = L[:, j] - L[:, i]
                    A[:, fi] += dl; A[:, fj] -= dl
                    a[i], a[j] = fj, fi
                else:
                    S[fi] -= d; S[fj] += d
    return bal + lw * cut, a, bal, cut / max(L.sum() / 2.0, 1e-9)


def assign_folds(units: list, unit_rows: dict, F: int, seed: int, restarts: int, ex,
                 L: np.ndarray | None = None, leak_w: float = 0.0):
    """units: list of scene ids; unit_rows[scene] -> train-table rows; L: (n_units, n_units) symmetric
    near-duplicate link mass between units. Returns ({scene: fold}, optimizer info)."""
    reasons = sorted({r for rows in unit_rows.values() for row in rows for r in row["reasons"]})
    causes = sorted({c for rows in unit_rows.values() for row in rows for c in row["causes"]})
    groups = sorted({row["group"] for rows in unit_rows.values() for row in rows})
    cols = (["img", "crack", "hotspot", "crack_img", "hot_img", "panel_eo", "panel_ir"]
            + [f"grp:{g}" for g in groups]
            + [f"grpanom:{g}:{a}" for g in RARE_GROUPS for a in ("crack", "hotspot")]
            + [f"cause:{c}" for c in causes] + [f"reason:{r}" for r in reasons])
    ci = {c: k for k, c in enumerate(cols)}
    U = np.zeros((len(units), len(cols)))
    for u, sc in enumerate(units):
        for row in unit_rows[sc]:
            U[u, ci["img"]] += 1
            U[u, ci["crack"]] += row["n_crack"]
            U[u, ci["hotspot"]] += row["n_hotspot"]
            U[u, ci["crack_img"]] += row["n_crack"] > 0
            U[u, ci["hot_img"]] += row["n_hotspot"] > 0
            U[u, ci["panel_eo"]] += row["n_panel_eo"]
            U[u, ci["panel_ir"]] += row["n_panel_ir"]
            U[u, ci[f"grp:{row['group']}"]] += 1
            if row["group"] in RARE_GROUPS:
                U[u, ci[f"grpanom:{row['group']}:crack"]] += row["n_crack"]
                U[u, ci[f"grpanom:{row['group']}:hotspot"]] += row["n_hotspot"]
            for c in row["causes"]:
                U[u, ci[f"cause:{c}"]] += 1
            for r in row["reasons"]:
                U[u, ci[f"reason:{r}"]] += 1
    if L is None:
        L = np.zeros((len(units), len(units)))
    res = list(ex.map(_optimize_once, [(U, cols, F, seed * 1000 + r, L, leak_w) for r in range(restarts)]))
    costs = [r[0] for r in res]
    best = int(np.argmin(costs))                          # ties -> lowest restart index (deterministic)
    a = res[best][1]
    # canonical fold ids: fold 0 holds the lexicographically smallest stem, etc.
    first_stem = {f: min(min(r["stem"] for r in unit_rows[units[u]]) for u in np.nonzero(a == f)[0])
                  for f in range(F)}
    relabel = {f: k for k, f in enumerate(sorted(first_stem, key=first_stem.get))}
    return ({sc: relabel[int(a[u])] for u, sc in enumerate(units)},
            {"cost": float(costs[best]), "balance_cost": float(res[best][2]),
             "cut_link_frac": float(res[best][3]), "leak_weight": leak_w, "restarts": restarts,
             "cost_quantiles": np.percentile(costs, [0, 50, 100]).round(4).tolist(),
             "n_units": len(units), "n_quantities": len(cols), "n_reasons": len(reasons), "causes": causes})


def fold_table(rows: list, fold_of: dict, F: int) -> list:
    out = []
    for f in range(F):
        rs = [r for r in rows if fold_of[r["stem"]] == f]
        grp = Counter(r["group"] for r in rs)
        rsn = [x for r in rs for x in r["reasons"]]
        out.append({
            "fold": f, "images": len(rs),
            "groups": dict(sorted(grp.items())),
            "panels_eo": sum(r["n_panel_eo"] for r in rs), "panels_ir": sum(r["n_panel_ir"] for r in rs),
            "crack": sum(r["n_crack"] for r in rs), "hotspot": sum(r["n_hotspot"] for r in rs),
            "crack_imgs": sum(r["n_crack"] > 0 for r in rs), "hot_imgs": sum(r["n_hotspot"] > 0 for r in rs),
            "distinct_reasons": len(set(rsn)),
            "distinct_crack_reasons": len({x for x in rsn if x.startswith("crack|")}),
            "distinct_hot_reasons": len({x for x in rsn if x.startswith("hotspot|")}),
            "causes": dict(sorted(Counter(c for r in rs for c in r["causes"]).items())),
            "rare_group_anoms": {g: {"crack": sum(r["n_crack"] for r in rs if r["group"] == g),
                                     "hotspot": sum(r["n_hotspot"] for r in rs if r["group"] == g)}
                                 for g in RARE_GROUPS},
        })
    return out


def _sheet_rows(pairs, stems_, scene_of, fold_of, title_fn, h=150):
    rows = []
    for a, b, d in pairs:
        ims = []
        for s in (stems_[a], stems_[b]):
            eo = C.read_rgb(C.raw_path("train", "EO", s))
            ir = C.read_rgb(C.raw_path("train", "IR", s))
            ims += [cv2.resize(eo, (int(h * 16 / 9), h), interpolation=cv2.INTER_AREA),
                    cv2.resize(ir, (int(h * 1.25), h), interpolation=cv2.INTER_AREA)]
        row = np.concatenate(ims, 1)
        cv2.putText(row, title_fn(a, b, d), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        rows.append(row)
    return np.concatenate(rows, 0) if rows else None


def build_scenes(ex, p: dict):
    """Train table + per-group shift-tolerant distance matrices + two clusterings:
    unit_of   : never-split fold units = complete linkage @scene_unit_thr  U  single link @scene_dup_thr
    segment_of: coarser 'scenes' = complete linkage @scene_cluster_thr  U  single link @scene_dup_thr
    and the unit-level near-duplicate link mass L[u,v] = sum_{i in u, j in v} (1 - D_ij/thr)_+^2."""
    rows = train_table()
    st = [r["stem"] for r in rows]
    with C.timed("stage1/folds/thumbnails"):
        thumbs = list(ex.map(_thumb, st, chunksize=8))
    thr, uthr, dup, S = (float(p["scene_cluster_thr"]), float(p["scene_unit_thr"]),
                         float(p["scene_dup_thr"]), int(p["scene_shift"]))
    unit_of, segment_of, Dg, gidx = {}, {}, {}, {}
    with C.timed("stage1/folds/scene_clustering"):
        gl = np.array([r["group"] for r in rows])
        for g in sorted(set(gl)):
            idx = np.nonzero(gl == g)[0]
            D = scene_distances(thumbs, idx, S, ex)
            Dg[g], gidx[g] = D, idx
            for i, l in zip(idx, cluster_scenes(D, uthr, dup)):
                unit_of[st[i]] = f"{g}_u{l:03d}"
            for i, l in zip(idx, cluster_scenes(D, thr, dup)):
                segment_of[st[i]] = f"{g}_s{l:03d}"
    units = sorted(set(unit_of.values()))
    ui = {u: k for k, u in enumerate(units)}
    L = np.zeros((len(units), len(units)))
    for g, D in Dg.items():
        uid = np.array([ui[unit_of[st[i]]] for i in gidx[g]])
        w = np.clip(1.0 - D / thr, 0.0, None) ** 2
        np.fill_diagonal(w, 0.0)
        np.add.at(L, (uid[:, None], uid[None, :]), w)
    np.fill_diagonal(L, 0.0)
    return rows, st, Dg, gidx, unit_of, segment_of, units, L


def leakage_report(st, Dg, gidx, fold_of, unit_of, segment_of, p) -> dict:
    """How much near-duplicate structure crosses fold boundaries (lower = more honest validation)."""
    nn_cross, nn_same, pairs = [], [], {0.03: [0, 0], 0.06: [0, 0], float(p["scene_cluster_thr"]): [0, 0]}
    boundary = []
    for g, D in Dg.items():
        idx = gidx[g]
        fo = np.array([fold_of[st[i]] for i in idx])
        un = np.array([unit_of[st[i]] for i in idx])
        Dm = D + np.eye(len(D)) * 9
        for k in range(len(idx)):
            other = fo != fo[k]
            same = (fo == fo[k]) & (np.arange(len(idx)) != k)
            if other.any():
                nn_cross.append(Dm[k, other].min())
            if same.any():
                nn_same.append(Dm[k, same].min())
        iu = np.triu_indices(len(idx), 1)
        cross = fo[iu[0]] != fo[iu[1]]
        for t in pairs:
            close = D[iu] < t
            pairs[t][0] += int((close & cross).sum())
            pairs[t][1] += int(close.sum())
        diff_unit = un[iu[0]] != un[iu[1]]
        for a, b, d in zip(iu[0][diff_unit], iu[1][diff_unit], D[iu][diff_unit]):
            boundary.append((float(d), int(idx[a]), int(idx[b])))
    boundary.sort()
    seg_folds = defaultdict(set)
    for s_ in st:
        seg_folds[segment_of[s_]].add(fold_of[s_])
    multi = [s_ for s_, f in seg_folds.items() if len(f) > 1]
    return {
        "nn_dist_other_fold_q1_5_25_50": np.percentile(nn_cross, [1, 5, 25, 50]).round(4).tolist(),
        "nn_dist_same_fold_q1_5_25_50": np.percentile(nn_same, [1, 5, 25, 50]).round(4).tolist(),
        "close_pairs_cross_fold": {f"D<{t}": {"cross": c, "total": n, "frac": round(c / max(n, 1), 4)}
                                   for t, (c, n) in pairs.items()},
        "segments_split_across_folds": f"{len(multi)}/{len(seg_folds)}",
        "closest_cross_unit_pairs": [[st[a], st[b], round(d, 4)] for d, a, b in boundary[:20]],
    }, boundary


def step_folds(args, ex):
    p = s1()
    F = int(C.cfg().get("n_folds", C.N_FOLDS))
    seed = int(C.cfg().get("seed", 2026))
    jpath, cpath = C.folds_path(), C.SPLITS / "folds_v1.csv"
    if jpath.exists() and cpath.exists() and not args.force:
        print(f"[folds] exists -> skip ({jpath})")
        return C.read_json(jpath)["meta"]
    rows, st, Dg, gidx, unit_of, segment_of, units, L = build_scenes(ex, p)
    unit_rows = defaultdict(list)
    for r in rows:
        unit_rows[unit_of[r["stem"]]].append(r)
    with C.timed("stage1/folds/balance"):
        fold_of_unit, opt = assign_folds(units, unit_rows, F, seed, int(p["fold_restarts"]), ex,
                                         L=L, leak_w=float(p["scene_leak_weight"]))
    fold_of = {s_: fold_of_unit[unit_of[s_]] for s_ in st}
    table = fold_table(rows, fold_of, F)
    leak, boundary = leakage_report(st, Dg, gidx, fold_of, unit_of, segment_of, p)
    usz, ssz = Counter(unit_of.values()), Counter(segment_of.values())
    per_group = {}
    for g, idx in gidx.items():
        us = [usz[u] for u in {unit_of[st[i]] for i in idx}]
        ss = [ssz[u] for u in {segment_of[st[i]] for i in idx}]
        per_group[g] = {"images": len(idx), "units": len(us), "max_unit": max(us), "segments": len(ss),
                        "max_segment": max(ss), "folds_present": sorted({fold_of[st[i]] for i in idx}),
                        "images_per_fold": [sum(fold_of[st[i]] == f for i in idx) for f in range(F)]}
    meta = {
        "seed": seed, "n_folds": F,
        "method": "near-duplicate units (shift-tolerant EO+IR thumbnails) -> stratified multi-objective "
                  "balancer with same-scene leakage penalty (move/swap hill climbing, best of restarts)",
        "scene_descriptor": f"EO {THUMB['EO']} + IR {THUMB['IR']} gray+fg thumbnails, shift +-{p['scene_shift']} cells, "
                            "mean-abs, averaged over modalities",
        "scene_cluster_thr": p["scene_cluster_thr"], "scene_unit_thr": p["scene_unit_thr"],
        "scene_dup_thr": p["scene_dup_thr"], "scene_leak_weight": p["scene_leak_weight"],
        "n_units": len(units), "unit_size_hist": dict(sorted(Counter(usz.values()).items())),
        "n_segments": len(ssz), "segment_size_hist": dict(sorted(Counter(ssz.values()).items())),
        "per_group": per_group, "optimizer": opt, "leakage": leak,
        "per_fold": table, "scene_of": unit_of, "segment_of": segment_of,
    }
    C.write_json(jpath, {"fold_of": fold_of, "meta": meta})
    import pandas as pd
    pd.DataFrame([{"stem": r["stem"], "group": r["group"], "scene": unit_of[r["stem"]],
                   "segment": segment_of[r["stem"]], "fold": fold_of[r["stem"]],
                   "n_panel_eo": r["n_panel_eo"], "n_crack": r["n_crack"], "n_panel_ir": r["n_panel_ir"],
                   "n_hotspot": r["n_hotspot"]} for r in rows]).to_csv(cpath, index=False)
    C.write_json(C.DIAG / "folds_v1_report.json", {k: v for k, v in meta.items() if k not in ("scene_of", "segment_of")})
    scene_of, sizes = unit_of, usz

    # visual checks: closest pairs that were put in different scenes, and a few scene examples
    VIS.mkdir(parents=True, exist_ok=True)
    sheet = _sheet_rows([(a, b, d) for d, a, b in boundary[:14]], st, scene_of, fold_of,
                        lambda a, b, d: f"d={d:.3f} {st[a]}[{scene_of[st[a]]} f{fold_of[st[a]]}] "
                                        f"{st[b]}[{scene_of[st[b]]} f{fold_of[st[b]]}]")
    if sheet is not None:
        cv2.imwrite(str(VIS / "scene_boundary_pairs.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), PNG_PARAMS)
    rng = np.random.default_rng(seed)
    multi = [sc for sc in units if sizes[sc] >= 4]
    pick = [multi[i] for i in rng.choice(len(multi), min(6, len(multi)), replace=False)]
    srows = []
    for sc in pick:
        mem = sorted(r["stem"] for r in unit_rows[sc])
        mem = [mem[i] for i in np.linspace(0, len(mem) - 1, min(6, len(mem))).astype(int)]
        tiles = [cv2.resize(C.read_rgb(C.raw_path("train", "EO", s)), (240, 135), interpolation=cv2.INTER_AREA)
                 for s in mem]
        tiles += [np.zeros_like(tiles[0])] * (6 - len(tiles))
        row = np.concatenate(tiles, 1)
        cv2.putText(row, f"{sc} n={sizes[sc]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        srows.append(row)
    if srows:
        cv2.imwrite(str(VIS / "scene_examples.png"), cv2.cvtColor(np.concatenate(srows, 0), cv2.COLOR_RGB2BGR),
                    PNG_PARAMS)
    _print_fold_table(table, meta)
    return meta


def _print_fold_table(table, meta):
    print(f"[folds] units={meta['n_units']} {meta['unit_size_hist']}  segments={meta['n_segments']}")
    print(f"[folds] optimizer={json.dumps({k: v for k, v in meta['optimizer'].items() if k != 'causes'})}")
    print(f"[folds] leakage={json.dumps({k: v for k, v in meta['leakage'].items() if k != 'closest_cross_unit_pairs'})}")
    for g, v in meta["per_group"].items():
        print(f"   {g}: imgs={v['images']:3d} units={v['units']:3d} maxU={v['max_unit']:3d} "
              f"segs={v['segments']:3d} maxS={v['max_segment']:3d} per_fold={v['images_per_fold']}")
    print(" fold imgs panelsEO panelsIR crack hot crackImg hotImg reasons(c/h) groups")
    for t in table:
        print(f" {t['fold']:4d} {t['images']:4d} {t['panels_eo']:8d} {t['panels_ir']:8d} {t['crack']:5d} "
              f"{t['hotspot']:3d} {t['crack_imgs']:8d} {t['hot_imgs']:6d} "
              f"{t['distinct_reasons']:3d}({t['distinct_crack_reasons']}/{t['distinct_hot_reasons']}) "
              f"{' '.join(f'{g}:{n}' for g, n in t['groups'].items())}")


# ============================================================================ per-image processing
def _gt_union(mod: str, stem: str, shape) -> tuple:
    from PIL import Image, ImageDraw
    d = json.loads(C.label_path(mod, stem).read_text(encoding="utf-8"))
    H, W = shape
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    polys = []
    for s in d.get("shapes", []):
        pts = [(float(x), float(y)) for x, y in s["points"]]
        if len(pts) >= 3:
            dr.polygon(pts, fill=255)
        polys.append((s["label"], pts))
    return np.asarray(img) > 127, polys


def _iou(a, b) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def _grad(L: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _bright_stats(v: np.ndarray) -> dict:
    v = v.astype(np.float32)
    return {"mean": float(v.mean()), "std": float(v.std()), "p99": float(np.percentile(v, 99))}


def process_image(task) -> dict:
    """All stage-1 outputs + statistics for one (split, stem) pair (EO and IR)."""
    split, stem, force = task
    p = P.stage1_params()
    rec = {"split": split, "stem": stem}
    for mod in C.MODS:
        rgb = C.read_rgb(C.raw_path(split, mod, stem))
        H, W = rgb.shape[:2]
        raw = rgb.max(axis=2) > int(p["black_thr"])
        m = P.clean_mask(raw, p)
        mp = C.mask_path(split, mod, stem)
        if force or not mp.exists():
            imwrite_atomic(mp, (m * 255).astype(np.uint8), rgb=False)
        ncomp = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1
        pre = f"{mod.lower()}_"
        rec.update({pre + "w": W, pre + "h": H, pre + "size_ok": (W, H) == C.IMG_WH[mod],
                    pre + "fg_frac": float(m.mean()), pre + "n_comp": int(ncomp),
                    pre + "raw_vs_clean_px": int((raw != m).sum())})
        polys = []
        if split == "train":
            gtm, polys = _gt_union(mod, stem, (H, W))
            rec[pre + "iou_raw"] = _iou(raw, gtm)
            rec[pre + "iou_clean"] = _iou(m, gtm)
            rec[pre + "fg_in_gt"] = float(np.logical_and(m, gtm).sum() / max(m.sum(), 1))
            rec[pre + "gt_in_fg"] = float(np.logical_and(m, gtm).sum() / max(gtm.sum(), 1))
        if not m.any():
            continue
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if mod == "EO":
            out, info = P.eo_glare_norm(rgb, m, p, return_info=True)
            npth = C.norm_path(split, "EO", stem)
            if force or not npth.exists():
                imwrite_atomic(npth, out)
            L0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 255.0
            L1 = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 255.0
            b = _bright_stats(luma[m])
            rec.update({"eo_bright_" + k: v for k, v in b.items()})
            rec.update({"eo_glare_frac": info["glare_frac_before"], "eo_glare_frac_after": info["glare_frac_after"],
                        "eo_knee_eff": info["knee_eff"],
                        "eo_norm_fg_equal": bool(np.array_equal(P.clean_mask(out.max(axis=2) > 14, p), m))})
            # gradient check: crack polygons should keep their edge contrast, specular peaks lose it
            g0, g1 = _grad(L0), _grad(L1)
            ero = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # skip canvas edges
            rec["eo_grad_mask_ratio"] = float(g1[ero].mean() / max(g0[ero].mean(), 1e-6)) if ero.any() else None
            glare = ero & (L0 > 0.94)
            rec["eo_grad_glare_ratio"] = (float(g1[glare].mean() / max(g0[glare].mean(), 1e-6))
                                          if glare.sum() > 50 else None)
            cracks = [pts for lb, pts in polys if lb == "crack"]
            if cracks:
                cm = np.zeros((H, W), np.uint8)
                for pts in cracks:
                    cv2.fillPoly(cm, [np.round(np.asarray(pts)).astype(np.int32)], 1)
                cm = (cm > 0) & ero
                if cm.sum() > 20:
                    rec["eo_grad_crack_ratio"] = float(g1[cm].mean() / max(g0[cm].mean(), 1e-6))
                    # local contrast of the crack region relative to the whole module area
                    rec["eo_crack_contrast_before"] = float(g0[cm].mean() / max(g0[ero].mean(), 1e-6))
                    rec["eo_crack_contrast_after"] = float(g1[cm].mean() / max(g1[ero].mean(), 1e-6))
        else:
            gray, info = P.ir_to_gray(rgb, m, p)
            gp = ir_gray_path(split, stem)
            if force or not gp.exists():
                imwrite_atomic(gp, gray, rgb=False)
            th = P.ir_thermal3(gray, m, p)
            tp = C.norm_path(split, "IR", stem)
            if force or not tp.exists():
                imwrite_atomic(tp, th)
            b = _bright_stats(gray[m])
            rec.update({"ir_bright_" + k: v for k, v in b.items()})
            rec.update({"ir_luma_median": float(np.median(luma[m])), "ir_gray_median": float(np.median(gray[m])),
                        "ir_sat_frac": float((gray[m] >= 240).mean()),
                        "ir_rise_hot_frac": float((th[..., 1][m] >= 200).mean()),
                        "ir_pseudo": info["pseudo"], "ir_color_score": info["color_score"],
                        "ir_palette": info.get("palette"), "ir_method": info.get("method"),
                        "ir_palette_err": info.get("err", 0.0), "ir_palette_err_p90": info.get("err_p90"),
                        "ir_second": info.get("second"), "ir_second_err": info.get("second_err"),
                        "ir_gray_fg_equal": bool(np.array_equal(P.clean_mask(gray > 14, p), m))})
    return rec


def step_images(args, ex):
    import pandas as pd
    todo = [(sp, s) for sp in C.SPLIT_NAMES for s in C.stems(sp)]
    if args.limit:
        todo = [(sp, s) for sp in C.SPLIT_NAMES for s in C.stems(sp)[:args.limit]]

    def outputs(sp, s):
        return [C.mask_path(sp, "EO", s), C.mask_path(sp, "IR", s), C.norm_path(sp, "EO", s),
                C.norm_path(sp, "IR", s), ir_gray_path(sp, s)]
    complete = all(o.exists() for sp, s in todo for o in outputs(sp, s))
    if complete and STATS_PATH.exists() and PALETTE_INFO.exists() and not args.force and not args.limit:
        print("[images] all cache files + stats exist -> skip")
        return pd.read_parquet(STATS_PATH)
    with C.timed(f"stage1/images ({len(todo)} pairs)"):
        recs = []
        t0 = time.time()
        for k, r in enumerate(ex.map(process_image, [(sp, s, args.force) for sp, s in todo], chunksize=2)):
            recs.append(r)
            if (k + 1) % 200 == 0:
                print(f"   {k + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    if not args.limit:
        C.save_df(df, STATS_PATH)
        info = {C.key_of(r["split"], "IR", r["stem"]):
                {k[3:]: r.get(k) for k in ("ir_pseudo", "ir_color_score", "ir_palette", "ir_method",
                                           "ir_palette_err", "ir_palette_err_p90", "ir_second", "ir_second_err")}
                for r in recs}
        C.write_json(PALETTE_INFO, info)
    return df


# ============================================================================ profile
def _q(v, qs=(5, 25, 50, 75, 95)):
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(v) == 0:
        return None
    return {"mean": round(float(v.mean()), 4), **{f"p{q}": round(float(np.percentile(v, q)), 4) for q in qs}}


def _roundtrip_task(args):
    stem, pal, quality = args
    rgb = C.read_rgb(C.raw_path("train", "IR", stem))
    m = P.fg_mask(rgb)
    g, _ = P.ir_to_gray(rgb, m)
    rng = np.random.default_rng(zlib.crc32(f"{stem}|{pal}|{quality}".encode()))
    col = P.random_colormap(g, rng, mask=m, palettes=(pal,), quality=(quality, quality), p_clip=0.0)
    g2, info = P.ir_to_gray(col, m)
    e = np.abs(g2[m].astype(np.int32) - g[m].astype(np.int32))
    corr = float(np.corrcoef(g2[m].astype(float), g[m].astype(float))[0, 1]) if g[m].std() > 0 else 1.0
    return {"palette": pal, "quality": quality, "picked": info.get("palette"), "method": info.get("method"),
            "err": info.get("err"), "mae": float(e.mean()), "p95": float(np.percentile(e, 95)), "corr": corr}


def step_profile(df, args, ex):
    from sklearn.covariance import LedoitWolf
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "splits": {}}
    for sp in C.SPLIT_NAMES:
        d = df[df.split == sp]
        for mod in C.MODS:
            pre = mod.lower() + "_"
            rec = {"n_images": int(len(d)),
                   "size_ok": int(d[pre + "size_ok"].sum()),
                   "sizes": dict(Counter(f"{w}x{h}" for w, h in zip(d[pre + "w"], d[pre + "h"]))),
                   "fg_frac": _q(d[pre + "fg_frac"]), "n_components": _q(d[pre + "n_comp"]),
                   "bright_mean": _q(d[pre + "bright_mean"]), "bright_std": _q(d[pre + "bright_std"]),
                   "bright_p99": _q(d[pre + "bright_p99"])}
            if mod == "EO":
                rec.update({"glare_frac_L>0.94": _q(d["eo_glare_frac"]),
                            "glare_frac_after_norm": _q(d["eo_glare_frac_after"]),
                            "knee_eff": _q(d["eo_knee_eff"]),
                            "norm_preserves_fg_mask": int(d["eo_norm_fg_equal"].sum())})
            else:
                pseudo = d["ir_pseudo"].astype(bool)
                rec.update({"pseudo_colour_frac": round(float(pseudo.mean()), 4),
                            "n_pseudo": int(pseudo.sum()),
                            "palette_hist": dict(Counter(d.loc[pseudo, "ir_palette"])),
                            "method_hist": dict(Counter(d["ir_method"])),
                            "palette_err_pseudo": _q(d.loc[pseudo, "ir_palette_err"]),
                            "second_best_err_pseudo": _q(d.loc[pseudo, "ir_second_err"]),
                            "second_best_hist": dict(Counter(d.loc[pseudo, "ir_second"])),
                            "sat_frac_gray>=240": _q(d["ir_sat_frac"]),
                            "sat_frac_pseudo": _q(d.loc[pseudo, "ir_sat_frac"]),
                            "sat_frac_gray_imgs": _q(d.loc[~pseudo, "ir_sat_frac"]),
                            "bright_p99_pseudo": _q(d.loc[pseudo, "ir_bright_p99"]),
                            "bright_p99_gray_imgs": _q(d.loc[~pseudo, "ir_bright_p99"]),
                            "gray_median_pseudo": _q(d.loc[pseudo, "ir_gray_median"]),
                            "luma_median_pseudo": _q(d.loc[pseudo, "ir_luma_median"]),
                            "gray_median_gray_imgs": _q(d.loc[~pseudo, "ir_gray_median"]),
                            "gray_preserves_fg_mask": int(d["ir_gray_fg_equal"].sum())})
            if sp == "train":
                rec["mask_iou_vs_gt_union"] = {"raw": _q(d[pre + "iou_raw"], (0, 1, 5, 50)),
                                               "clean": _q(d[pre + "iou_clean"], (0, 1, 5, 50)),
                                               "fg_inside_gt": _q(d[pre + "fg_in_gt"], (0, 5, 50)),
                                               "gt_covered_by_fg": _q(d[pre + "gt_in_fg"], (0, 5, 50))}
            out["splits"][f"{sp}/{mod}"] = rec
    tr = df[df.split == "train"]
    G = C.groups()
    out["eo_by_train_group"] = {
        g: {"n": int(len(x)), "glare_frac_mean": round(float(x.eo_glare_frac.mean()), 4),
            "bright_mean": round(float(x.eo_bright_mean.mean()), 2), "knee_eff_median": round(float(x.eo_knee_eff.median()), 3)}
        for g, x in tr.assign(group=tr.stem.map(G)).groupby("group")}
    out["eo_gradient_check"] = {
        "doc": "ratio = mean |grad L| after / before; crack_contrast = crack-region grad / module grad",
        "in_mask": _q(tr.eo_grad_mask_ratio), "glare_pixels_L>0.94": _q(df.eo_grad_glare_ratio),
        "crack_polygons": _q(tr.get("eo_grad_crack_ratio", [])),
        "crack_contrast_before": _q(tr.get("eo_crack_contrast_before", [])),
        "crack_contrast_after": _q(tr.get("eo_crack_contrast_after", []))}

    # unusual test images: Mahalanobis distance to the train distribution of per-image stats
    feats = {"EO": ["eo_fg_frac", "eo_n_comp", "eo_bright_mean", "eo_bright_std", "eo_bright_p99", "eo_glare_frac"],
             "IR": ["ir_fg_frac", "ir_n_comp", "ir_bright_mean", "ir_bright_std", "ir_bright_p99", "ir_sat_frac"]}
    out["unusual_test"] = {}
    for mod, cols in feats.items():
        def X(d):
            x = d[cols].astype(float).to_numpy().copy()
            x[:, 1] = np.log1p(x[:, 1])
            return x
        Xtr, Xte = X(df[df.split == "train"]), X(df[df.split == "test"])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        lw = LedoitWolf().fit((Xtr - mu) / sd)
        dtr = np.sqrt(lw.mahalanobis((Xtr - mu) / sd))
        dte = np.sqrt(lw.mahalanobis((Xte - mu) / sd))
        te = df[df.split == "test"].reset_index(drop=True)

        def top_list(sel):
            order = [i for i in np.argsort(-dte) if sel[i]][:12]
            return [{"stem": te.stem[i], "maha": round(float(dte[i]), 3),
                     **{c: round(float(te.loc[i, c]), 4) for c in cols},
                     **({"pseudo": bool(te.loc[i, "ir_pseudo"])} if mod == "IR" else {})} for i in order]
        rec = {"features": cols, "train_maha_p99": round(float(np.percentile(dtr, 99)), 3),
               "test_frac_above_train_p99": round(float((dte > np.percentile(dtr, 99)).mean()), 4),
               "test_maha_quantiles": np.percentile(dte, [50, 90, 99]).round(3).tolist(),
               "top": top_list(np.ones(len(te), bool))}
        if mod == "IR":
            pseudo = te.ir_pseudo.astype(bool).to_numpy()
            thr99 = np.percentile(dtr, 99)
            rec["test_frac_above_train_p99_pseudo"] = round(float((dte[pseudo] > thr99).mean()), 4)
            rec["test_frac_above_train_p99_gray"] = round(float((dte[~pseudo] > thr99).mean()), 4)
            rec["top_gray_only"] = top_list(~pseudo)
        out["unusual_test"][mod] = rec

    # colormap round-trip accuracy on real train IR images (validates ir_to_gray + augmentation)
    rng = np.random.default_rng(int(C.cfg().get("seed", 2026)))
    st = list(C.stems("train"))
    sample = [st[i] for i in sorted(rng.choice(len(st), 40, replace=False))]
    tasks = [(s, pal, q) for s in sample for pal in P.palette_names() for q in (60, 80, 95)]
    with C.timed("stage1/profile/roundtrip_check"):
        rt = list(ex.map(_roundtrip_task, tasks, chunksize=4))
    by = defaultdict(list)
    for r in rt:
        by[r["palette"]].append(r)
    out["ir_roundtrip_check"] = {
        pal: {"n": len(v), "identified": round(float(np.mean([r["picked"] == pal for r in v])), 3),
              "methods": dict(Counter(r["method"] for r in v)),
              "mae_mean": round(float(np.mean([r["mae"] for r in v])), 3),
              "p95_mean": round(float(np.mean([r["p95"] for r in v])), 3),
              "corr_min": round(float(np.min([r["corr"] for r in v])), 4),
              "mae_q60": round(float(np.mean([r["mae"] for r in v if r["quality"] == 60])), 3),
              "mae_q95": round(float(np.mean([r["mae"] for r in v if r["quality"] == 95])), 3)}
        for pal, v in by.items()}
    C.write_json(C.DIAG / "train_vs_test_profile.json", out)
    return out


# ============================================================================ visualisations
def _label(img, text):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def _save(name, img):
    VIS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(VIS / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), PNG_PARAMS)


def _glare_center(rgb, m):
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    b = cv2.GaussianBlur(((L > 240) & m).astype(np.float32), (0, 0), 25)
    y, x = np.unravel_index(int(np.argmax(b)), b.shape)
    return y, x


def _crop(img, cy, cx, h, w):
    H, W = img.shape[:2]
    y0, x0 = int(np.clip(cy - h // 2, 0, max(H - h, 0))), int(np.clip(cx - w // 2, 0, max(W - w, 0)))
    return img[y0:y0 + h, x0:x0 + w]


def step_vis(df, args):
    G = C.groups()
    tr = df[df.split == "train"].assign(group=lambda d: d.stem.map(G))
    te = df[df.split == "test"]
    # 1. EO glare suppression on the brightest-glare G05..G12 panels (+2 test)
    normal_groups = [f"G{k:02d}" for k in range(5, 13)]
    picks = list(tr[tr.group.isin(normal_groups)].sort_values("eo_glare_frac", ascending=False).stem[:6])
    picks_te = list(te.sort_values("eo_glare_frac", ascending=False).stem[:2])
    rows = []
    for sp, s in [("train", x) for x in picks] + [("test", x) for x in picks_te]:
        rgb = C.read_rgb(C.raw_path(sp, "EO", s))
        out = C.read_rgb(C.norm_path(sp, "EO", s))
        m = C.load_mask(sp, "EO", s)
        cy, cx = _glare_center(rgb, m)
        full = [cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA) for x in (rgb, out)]
        zoom = [cv2.resize(_crop(x, cy, cx, 360, 640), (640, 360)) for x in (rgb, out)]
        g = G.get(s, "test")
        rows.append(np.concatenate([_label(full[0], f"{s} {g} raw"), _label(full[1], "glare-norm"),
                                    _label(zoom[0], "zoom raw (1:1)"), _label(zoom[1], "zoom norm")], 1))
    _save("eo_glare_before_after.png", np.concatenate(rows, 0))
    # 2. crack crops (prefer cracks in images with glare) before/after at 1:1
    gt = C.load_gt("EO")
    crack_rows = []
    # 3 cracks on the brightest-glare panels (G01/G03-like) + 3 on dark panels (G04/G07)
    by_glare = tr.sort_values("eo_glare_frac", ascending=False)
    order = (list(by_glare.stem) + list(by_glare[by_glare.group.isin(["G04", "G07"])].stem[::-1]))
    seen = set()
    for s in order:
        if s in seen:
            continue
        seen.add(s)
        if len(crack_rows) == 3 and G[s] not in ("G04", "G07"):
            continue
        objs = [o for o in gt[C.key_of("train", "EO", s)] if o["label"] == "crack"]
        if not objs:
            continue
        q = np.asarray(objs[0]["points"])
        cy, cx = q[:, 1].mean(), q[:, 0].mean()
        h = int(np.clip((q[:, 1].max() - q[:, 1].min()) * 1.3, 160, 400))
        w = int(h * 1.5)
        rgb = C.read_rgb(C.raw_path("train", "EO", s))
        out = C.read_rgb(C.norm_path("train", "EO", s))
        a, b = (cv2.resize(_crop(x, int(cy), int(cx), h, w), (480, 320)) for x in (rgb, out))
        crack_rows.append(np.concatenate([_label(a, f"{s} {G[s]} crack raw"), _label(b, "glare-norm")], 1))
        if len(crack_rows) >= 6:
            break
    if crack_rows:
        _save("eo_crack_crops_before_after.png", np.concatenate(crack_rows, 0))
    # 3. IR pseudo-colour inversion on coloured test images
    col = te[te.ir_pseudo.astype(bool)].sort_values("stem")
    idx = np.linspace(0, len(col) - 1, min(6, len(col))).astype(int) if len(col) else []
    rows = []
    for s in col.stem.iloc[idx] if len(col) else []:
        rgb = C.read_rgb(C.raw_path("test", "IR", s))
        gray = cv2.imread(str(ir_gray_path("test", s)), cv2.IMREAD_GRAYSCALE)
        th = C.read_rgb(C.norm_path("test", "IR", s))
        luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        r = col[col.stem == s].iloc[0]
        tiles = [_label(rgb.copy(), f"{s} raw"), _label(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), f"inv {r.ir_palette} e={r.ir_palette_err:.1f}"),
                 _label(cv2.cvtColor(luma, cv2.COLOR_GRAY2RGB), "BT.601 luma"),
                 _label(cv2.cvtColor(th[..., 1], cv2.COLOR_GRAY2RGB), "ch1 rise"),
                 _label(cv2.cvtColor(th[..., 2], cv2.COLOR_GRAY2RGB), "ch2 grad")]
        rows.append(np.concatenate([cv2.resize(t, (384, 307), interpolation=cv2.INTER_AREA) for t in tiles], 1))
    if rows:
        _save("ir_palette_inversion_test.png", np.concatenate(rows, 0))
    # 4. palette LUTs + luma monotonicity
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = P.palette_names()
    fig, axs = plt.subplots(len(names), 2, figsize=(11, 1.1 * len(names)), gridspec_kw={"width_ratios": [3, 2]})
    for k, n in enumerate(names):
        lut = P.palette_lut(n)
        axs[k, 0].imshow(lut[None, :, :], aspect="auto")
        axs[k, 0].set_yticks([]); axs[k, 0].set_ylabel(n, rotation=0, ha="right", va="center")
        y, mono, _, _ = P._palette_luma(n)
        axs[k, 1].plot(y, color="k"); axs[k, 1].set_ylim(0, 260)
        axs[k, 1].set_title(f"luma vs index ({'monotone' if mono else 'NOT monotone -> nearest-colour'})", fontsize=7)
        axs[k, 1].tick_params(labelsize=6); axs[k, 0].tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(VIS / "palette_luts.png", dpi=90)
    plt.close(fig)
    # 5. augmentation examples: synthetic glare on normal EO, colormap round trip on train IR
    rng = np.random.default_rng(int(C.cfg().get("seed", 2026)))
    normals = tr[(tr.group.isin(normal_groups))].stem.tolist()
    rows = []
    for s in [normals[i] for i in rng.choice(len(normals), 4, replace=False)]:
        rgb = C.read_rgb(C.raw_path("train", "EO", s))
        m = C.load_mask("train", "EO", s)
        aug, al = P.synth_glare(rgb, m, rng, return_alpha=True)
        rows.append(np.concatenate([cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA) for x in
                                    (_label(rgb.copy(), f"{s} raw"), _label(aug, "synth_glare"),
                                     _label(cv2.cvtColor((al * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB), "alpha"))], 1))
    _save("aug_synth_glare.png", np.concatenate(rows, 0))
    rows = []
    for s in [st for st in tr.stem.tolist()[::260]][:4]:
        gray = cv2.imread(str(ir_gray_path("train", s)), cv2.IMREAD_GRAYSCALE)
        m = C.load_mask("train", "IR", s)
        col = P.random_colormap(gray, rng, mask=m, palettes=("ironbow",), p_clip=1.0)
        col2 = P.random_colormap(gray, rng, mask=m, palettes=("turbo", "rainbow", "plasma"), p_clip=0.0)
        back, _ = P.ir_to_gray(col2, m)
        diff = np.clip(np.abs(back.astype(int) - gray.astype(int)) * 10, 0, 255).astype(np.uint8)
        tiles = [_label(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), f"{s} gray"), _label(col, "ironbow+AGC clip+jpeg"),
                 _label(col2, "random palette+jpeg"), _label(cv2.cvtColor(back, cv2.COLOR_GRAY2RGB), "round-trip gray"),
                 _label(cv2.cvtColor(diff, cv2.COLOR_GRAY2RGB), "|diff| x10")]
        rows.append(np.concatenate([cv2.resize(t, (320, 256), interpolation=cv2.INTER_AREA) for t in tiles], 1))
    _save("aug_colormap_roundtrip.png", np.concatenate(rows, 0))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="folds,images,profile,vis")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N stems per split (no DONE flag)")
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    t0 = time.time()
    C.seed_everything(int(C.cfg().get("seed", 2026)))
    summary = {}
    with _pool(args.workers) as ex:
        if "folds" in steps and not args.limit:
            with C.timed("stage1/folds"):
                meta = step_folds(args, ex)
            summary["folds"] = {"n_units": meta["n_units"], "n_segments": meta["n_segments"],
                                "cut_link_frac": meta["optimizer"]["cut_link_frac"],
                                "close_pairs_cross_fold": meta["leakage"]["close_pairs_cross_fold"],
                                "per_fold": [{k: t[k] for k in ("fold", "images", "crack", "hotspot", "crack_imgs",
                                                                 "hot_imgs", "distinct_reasons")} for t in meta["per_fold"]]}
        df = None
        if any(s in steps for s in ("images", "profile", "vis")):
            df = step_images(args, ex) if ("images" in steps or not STATS_PATH.exists()) else \
                __import__("pandas").read_parquet(STATS_PATH)
            if args.limit:
                print(df.describe().T.to_string())
        if "profile" in steps and not args.limit:
            with C.timed("stage1/profile"):
                prof = step_profile(df, args, ex)
            sp = prof["splits"]
            summary["mask_iou"] = {m: sp[f"train/{m}"]["mask_iou_vs_gt_union"]["clean"] for m in C.MODS}
            summary["ir_test"] = {k: sp["test/IR"][k] for k in ("pseudo_colour_frac", "n_pseudo", "palette_hist",
                                                                 "method_hist", "palette_err_pseudo")}
            summary["eo_gradient_check"] = prof["eo_gradient_check"]
            summary["roundtrip_mae"] = {k: v["mae_mean"] for k, v in prof["ir_roundtrip_check"].items()}
    if "vis" in steps and not args.limit:
        with C.timed("stage1/vis"):
            step_vis(df, args)
    summary["runtime_sec"] = round(time.time() - t0, 1)
    full = set(steps) >= {"folds", "images", "profile", "vis"}
    if full and not args.limit:
        C.mark_done(STAGE, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
