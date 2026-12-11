# -*- coding: utf-8 -*-
"""Step C_data (CPU) of CNR, the colour-native white-point ranker: a GATED, trained challenger of the v20 formula
(docs/v20_hotspot/原理說明.md; configs/v20.yaml `cnr:`). Builds every input of the GPU steps; nothing is trained here.

    python -B src/s6cnr_data.py [--workers N]

Per module one perspective-rectified crop (cnr.crop.out_hw = 96 x 160, cnr.crop.margin context, long side horizontal)
with 3 channels computed with the s6v20_core API: idx = K.index_image (palette index, doc 3.2), w = K.white_image
(min(B,G,R)) and w - median(w over the eroded module mask K.module_roi_mask) + 128 (clipped). Tabular inputs = the
module's domain percentiles K.pct(peak), K.pct(wpeak), K.pct(wpeak_k) (K.image_features; pct over the module's domain).

(1) train-sim: the IR GT modules of the train images of cnr.sim.groups (default all G01..G12) rendered with the doc-8.4
    simulator and the estimated test palette. Copy 0 = the deterministic eval copy = K.simulate_pseudo with the sim:
    settings (P1-P99, JPEG 95) - its features are checked to equal V20_validate's cache/v20/feats_train_sim.parquet;
    copies 1..n_train_copies = training copies (auto-level percentiles and JPEG quality drawn per image and copy).
(2) test: the pseudo-colour modules of paths.base (cliff_safe) on the REAL test images; v20 features / ranking exactly
    as V20_select (K.features_frame + K.rank_frame); optional pseudo-labels (cnr.pl): positives = the top n_pos by v20
    score whose counterparts in adjacent frames, when they have any, are in the v20 top sel_n; negatives = pct(score)
    < neg_pct_max; the rest ignored.
(3) cross-fit folds: connected components of the adjacency graph (union of the verified pairs of cnr.folds.adjacency)
    are atomic; greedy balancing of their module counts over cnr.folds.n folds.
Products (cache/cnr/): sim_crops_c{copy}.npy (N_sim, 3, H, W) uint8, sim_meta.parquet, test_crops.npy,
test_meta.parquet, folds_test.json, data_manifest.json (sizes of every run's training pool).
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import hashlib
import os
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

import s6v20_core as K

C = V.C
CACHE = V.V2 / "cache" / "cnr"
SIM_META = CACHE / "sim_meta.parquet"
TEST_META = CACHE / "test_meta.parquet"
TEST_CROPS = CACHE / "test_crops.npy"
FOLDS_JSON = CACHE / "folds_test.json"
MANIFEST = CACHE / "data_manifest.json"
PRED_DIR = CACHE / "preds"
TAB = ("peak", "wpeak", "wpeak_k")
SRC_SIM, SRC_TEST = 0, 1


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [s6cnr_data] {msg}", flush=True)


def ccfg(c: dict | None = None) -> dict:
    c = c or K.cfg()
    if "cnr" not in c:
        raise KeyError(f"{K.CFG_PATH}: section `cnr:` missing")
    return c["cnr"]


def sim_crops_path(copy: int) -> Path:
    return CACHE / f"sim_crops_c{int(copy)}.npy"


def n_copies(cc: dict | None = None) -> int:
    return 1 + int((cc or ccfg())["sim"]["n_train_copies"])


def run_ids(cc: dict | None = None) -> list:
    cc = cc or ccfg()
    return [f"logo_{g}" for g in cc["runs"]["logo_groups"]] + [f"cf_f{k}" for k in range(int(cc["folds"]["n"]))]


def parse_run(run_id: str) -> tuple:
    """'logo_G01' -> ('logo', 'G01'); 'cf_f3' -> ('cf', 3)."""
    if run_id.startswith("logo_"):
        return "logo", run_id[5:]
    if run_id.startswith("cf_f") and run_id[4:].isdigit():
        return "cf", int(run_id[4:])
    raise ValueError(f"unknown CNR run {run_id!r} (logo_Gxx | cf_fK)")


def stable_salt(*parts) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0x7FFFFFFF


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def data_fingerprint(cc: dict | None = None) -> str:
    """Identity of the C_data products on disk: sha256 of the meta tables and the folds, size + mtime of every crop
    array of the configured copies. Every training run records it in its DONE.json; C_eval refuses predictions that
    were made on other C_data products (a re-run of C_data does not clear the GPU steps' DONE flags)."""
    h = hashlib.sha256()
    for p in (SIM_META, TEST_META, FOLDS_JSON):
        h.update(f"{p.name}:{sha256_file(p)};".encode())
    for p in [sim_crops_path(cp) for cp in range(n_copies(cc))] + [TEST_CROPS]:
        st = Path(p).stat()
        h.update(f"{Path(p).name}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- crop geometry
def crop_quad(pts) -> np.ndarray:
    """(4, 2) quad of a module polygon, ordered so that q0 -> q1 / q3 -> q2 is the LONGER pair of opposite sides (it
    becomes horizontal in the crop). 2 points = rectangle (doc 3.3); other non-4-point polygons -> v1 quad_from_points
    (max-area quad of the hull)."""
    q = K.quad_pts(pts)
    if len(q) != 4:
        q = C.quad_from_points(q)
    q = np.asarray(C.order_quad(q), np.float64)
    horiz = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
    vert = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    if vert > horiz:
        q = np.roll(q, -1, axis=0)
    return q


def crop_dst(out_hw, margin: float) -> np.ndarray:
    """Destination of the module quad inside the crop: the inner rectangle leaving `margin` x the module's own side
    length of context on every side."""
    H, W = int(out_hw[0]), int(out_hw[1])
    mx = float(margin) * (W - 1) / (1.0 + 2.0 * float(margin))
    my = float(margin) * (H - 1) / (1.0 + 2.0 * float(margin))
    return np.array([[mx, my], [W - 1 - mx, my], [W - 1 - mx, H - 1 - my], [mx, H - 1 - my]], np.float64)


def crop_matrix(pts, out_hw, margin: float):
    """3x3 perspective matrix image -> crop, or None for a degenerate quad (area < 1 px)."""
    q = crop_quad(pts)
    if C.poly_area(q) < 1.0:
        return None
    M = cv2.getPerspectiveTransform(q.astype(np.float32), crop_dst(out_hw, margin).astype(np.float32))
    return M if np.isfinite(M).all() else None


def module_median_w(w: np.ndarray, pts, mask_cfg: dict) -> float:
    """median(w) over the doc-3.3 eroded module mask; the un-eroded polygon when the erosion leaves nothing; NaN when
    the module has no pixel inside the image."""
    for p in (mask_cfg, dict(mask_cfg, erode_iter=0)):
        r = K.module_roi_mask(pts, w.shape, p)
        if r is None:
            continue
        y0, x0, m = r
        if m.any():
            return float(np.median(w[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m]))
    return float("nan")


def module_crops(bgr: np.ndarray, polys: list, pal: np.ndarray, c: dict) -> tuple:
    """(crops uint8 (n, 3, H, W), ok bool (n,), median w (n,)) of one BGR image. ok False: degenerate quad or no pixel
    of the module inside the image (the crop stays zero)."""
    cc = ccfg(c)["crop"]
    H, W = (int(x) for x in cc["out_hw"])
    off = float(cc["w_rel_offset"])
    idx = K.index_image(bgr, pal, int(c["palette"]["fg_thr"]))
    w = K.white_image(bgr)
    iw = np.ascontiguousarray(np.dstack([idx, w]))
    n = len(polys)
    crops = np.zeros((n, 3, H, W), np.uint8)
    ok = np.zeros(n, bool)
    med = np.full(n, np.nan)
    for i, pts in enumerate(polys):
        med[i] = module_median_w(w, pts, c["mask"])
        M = crop_matrix(pts, (H, W), float(cc["margin"]))
        if M is None or not np.isfinite(med[i]):
            continue
        wp = cv2.warpPerspective(iw, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        crops[i, 0] = wp[..., 0]
        crops[i, 1] = wp[..., 1]
        crops[i, 2] = np.clip(np.rint(wp[..., 1].astype(np.float64) - med[i] + off), 0, 255).astype(np.uint8)
        ok[i] = True
    return crops, ok, med


# ----------------------------------------------------------------------------- simulator copies
def sim_params(c: dict, image_id: int, copy: int) -> dict:
    """Render parameters of one image copy. Copy 0 = the doc-8.4 settings of `sim:` (deterministic eval copy); copies
    >= 1 draw the auto-level percentiles and the JPEG quality from cnr.sim (rng seeded by seed, image_id, copy)."""
    s, cs = c["sim"], ccfg(c)["sim"]
    if int(copy) == 0:
        return {"lo": float(s["auto_level"][0]), "hi": float(s["auto_level"][1]), "q": int(s["jpeg_quality"])}
    rng = np.random.default_rng([int(cs["seed"]), int(image_id), int(copy)])
    lo = float(rng.uniform(*[float(x) for x in cs["auto_level_lo"]]))
    hi = float(rng.uniform(*[float(x) for x in cs["auto_level_hi"]]))
    q = int(rng.integers(int(cs["jpeg_quality"][0]), int(cs["jpeg_quality"][1]) + 1))
    return {"lo": lo, "hi": hi, "q": q}


def render_copy(gray: np.ndarray, pal: np.ndarray, c: dict, prm: dict) -> np.ndarray:
    """K.simulate_pseudo with the copy's auto-level percentiles / JPEG quality (copy 0: exactly the sim: settings)."""
    s = dict(c["sim"], auto_level=[prm["lo"], prm["hi"]], jpeg_quality=int(prm["q"]))
    return K.simulate_pseudo(gray, pal, s)


def sim_image_records(gray: np.ndarray, polys: list, pal: np.ndarray, c: dict, image_id: int) -> list:
    """Every copy of one train image: render -> K.image_features + module_crops."""
    rd = c["neighbours"]["reading"]
    out = []
    for cp in range(n_copies(ccfg(c))):
        prm = sim_params(c, image_id, cp)
        img = render_copy(gray, pal, c, prm)
        f = K.image_features(img, polys, pal, c)
        crops, ok, med = module_crops(img, polys, pal, c)
        out.append({"params": prm, "peak": f["peak"], "wpeak": f["wpeak"], "wpeak_k": f[f"wpeak_k_{rd}"],
                    "n_px": f["n_px"], "crops": crops, "ok": ok, "med": med})
    return out


def _sim_worker(task: tuple) -> tuple:
    key, polys, pal, c, image_id = task
    gray = cv2.cvtColor(K.read_bgr(K.key_path(key)), cv2.COLOR_BGR2GRAY)          # as K._sim_feat_worker
    return key, sim_image_records(gray, polys, pal, c, image_id)


def _test_crop_worker(task: tuple) -> tuple:
    key, polys, pal, c = task
    crops, ok, med = module_crops(K.read_bgr(K.key_path(key)), polys, pal, c)
    return key, crops, ok, med


def imap(fn, tasks: list, workers: int):
    """Ordered lazy map (spawn pool, V.pool) - results are consumed one by one (the crops never pile up in RAM)."""
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            yield fn(t)
        return
    with V.pool(min(workers, len(tasks))) as pool:
        yield from pool.imap(fn, tasks, chunksize=1)


class NpyWriter:
    """(n, 3, H, W) uint8 .npy written in place through a memmap under a temporary name, renamed when closed."""

    def __init__(self, path: Path, n: int, hw):
        self.path = V.guard_write(Path(path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(f".{self.path.name}.tmp.npy")
        self.mm = np.lib.format.open_memmap(V.guard_write(self.tmp), mode="w+", dtype=np.uint8,
                                            shape=(int(n), 3, int(hw[0]), int(hw[1])))

    def put(self, a: int, arr: np.ndarray) -> None:
        self.mm[a:a + len(arr)] = arr

    def close(self) -> None:
        self.mm.flush()
        del self.mm
        os.replace(self.tmp, self.path)


# ----------------------------------------------------------------------------- (1) train-sim
def sim_groups(c: dict) -> set | None:
    g = ccfg(c)["sim"]["groups"]
    return None if str(g).lower() == "all" else set(g)


def build_sim(pal: np.ndarray, c: dict, workers: int):
    import pandas as pd
    cc = ccfg(c)
    hw = cc["crop"]["out_hw"]
    nc = n_copies(cc)
    grp = C.groups()
    gt = C.load_gt("IR")
    keep = sim_groups(c)
    tasks, rows = [], []
    for s in C.stems("train"):
        g = grp.get(s)
        if g is None or (keep is not None and g not in keep):
            continue
        k = C.key_of("train", "IR", s)
        objs = [o for o in gt[k] if o["label"] in K.LABELS_IR]
        if not objs:
            continue
        tasks.append((k, [o["points"] for o in objs], pal, c, stable_salt("cnr_sim", k)))
        for i, o in enumerate(objs):
            rows.append({"key": k, "stem": s, "group": g, "obj": i, "hot": o["label"] == "hotspot",
                         "n_pts": len(o["points"])})
    meta = pd.DataFrame(rows)
    n = len(meta)
    log(f"(1) train-sim: {len(tasks)} images, {n} GT modules ({int(meta['hot'].sum())} hotspots), {nc} copies "
        f"(copy 0 = doc-8.4 eval copy), crops {hw[0]}x{hw[1]}")
    writers = [NpyWriter(sim_crops_path(cp), n, hw) for cp in range(nc)]
    cols = {f"{f}_c{cp}": np.full(n, np.nan) for cp in range(nc) for f in ("peak", "wpeak", "wpeak_k", "med_w")}
    for cp in range(nc):
        cols[f"ok_c{cp}"] = np.zeros(n, bool)
        for p_ in ("lo", "hi", "q"):
            cols[f"{p_}_c{cp}"] = np.full(n, np.nan)
    n_px = np.zeros(n, np.int64)
    a, t0 = 0, time.time()
    for it, (k, recs) in enumerate(imap(_sim_worker, tasks, workers)):
        if k != tasks[it][0]:
            raise RuntimeError(f"out-of-order result {k} != {tasks[it][0]}")
        m = len(tasks[it][1])
        for cp, r in enumerate(recs):
            writers[cp].put(a, r["crops"])
            for f in ("peak", "wpeak", "wpeak_k"):
                cols[f"{f}_c{cp}"][a:a + m] = r[f]
            cols[f"med_w_c{cp}"][a:a + m] = r["med"]
            cols[f"ok_c{cp}"][a:a + m] = r["ok"]
            for p_ in ("lo", "hi", "q"):
                cols[f"{p_}_c{cp}"][a:a + m] = r["params"][p_]
        n_px[a:a + m] = recs[0]["n_px"]
        a += m
        if (it + 1) % 200 == 0:
            log(f"    {it + 1}/{len(tasks)} images [{time.time() - t0:.0f}s]")
    if a != n:
        raise RuntimeError(f"wrote {a} of {n} sim modules")
    for w_ in writers:
        w_.close()
    meta["n_px"] = n_px
    for k_, v_ in cols.items():
        meta[k_] = v_
    kind = c["select"].get("argsort_kind")
    for cp in range(nc):                               # domain percentiles: pct over every simulated module of the copy
        for f in TAB:
            meta[f"p_{f}_c{cp}"] = K.pct(meta[f"{f}_c{cp}"].to_numpy(), kind)
    meta["crop_ok"] = np.logical_and.reduce([meta[f"ok_c{cp}"].to_numpy() for cp in range(nc)])
    meta.insert(0, "row", np.arange(n, dtype=np.int64))
    return meta


def check_eval_copy(meta, c: dict) -> dict:
    """Copy 0 must reproduce V20_validate's doc-8.4 features (cache/v20/feats_train_sim.parquet) exactly."""
    p = K.CACHE / "feats_train_sim.parquet"
    if not p.exists():
        return {"checked": False, "why": f"{p} missing (step V20_validate)"}
    ref = V.load_df(p)
    rd = c["neighbours"]["reading"]
    ref = ref[["key", "obj", "peak", "wpeak", f"wpeak_k_{rd}", "n_px"]].rename(
        columns={"peak": "ref_peak", "wpeak": "ref_wpeak", f"wpeak_k_{rd}": "ref_wpeak_k", "n_px": "ref_n_px"})
    m = meta.merge(ref, on=["key", "obj"], how="inner")
    out = {"checked": True, "n_ref": int(len(ref)), "n_matched": int(len(m))}
    for a_, b_ in (("peak_c0", "ref_peak"), ("wpeak_c0", "ref_wpeak"), ("wpeak_k_c0", "ref_wpeak_k"),
                   ("n_px", "ref_n_px")):
        x = m[a_].to_numpy(np.float64)
        y = m[b_].to_numpy(np.float64)
        same_nan = np.array_equal(np.isnan(x), np.isnan(y))
        d = np.abs(x - y)
        out[a_] = {"max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else 0.0, "nan_pattern_equal": same_nan}
    out["identical"] = bool(out["n_matched"] == out["n_ref"] and all(
        out[k_]["max_abs_diff"] == 0.0 and out[k_]["nan_pattern_equal"] for k_ in ("peak_c0", "wpeak_c0", "wpeak_k_c0",
                                                                                   "n_px")))
    return out


# ----------------------------------------------------------------------------- (2) test pseudo-colour modules
def counterparts_of(corr: list, row: dict, n: int) -> list:
    """row -> [rows of its counterparts in adjacent frames] (K.correspondences: best IoU >= iou_same per frame)."""
    cps = [[] for _ in range(n)]
    for k, i, kb, j, _ in corr:
        cps[row[(k, i)]].append(row[(kb, j)])
    return cps


def pseudo_labels(score, sel, scored, cps: list, p: dict, kind=None) -> np.ndarray:
    """1 = positive: among the top p.n_pos by v20 score, every module whose counterparts in adjacent frames (if it
    has any) satisfy p.temporal_rule w.r.t. `sel` (the v20 top sel_n); 0 = negative: pct(score) < p.neg_pct_max;
    -1 = ignored. Unscored modules are never labelled when p.exclude_unscored."""
    s = np.asarray(score, np.float64)
    n = len(s)
    pl = np.full(n, -1, np.int8)
    elig = np.asarray(scored, bool) if p.get("exclude_unscored", True) else np.ones(n, bool)
    rule = str(p.get("temporal_rule", "all"))
    if rule not in ("all", "any", "majority"):
        raise ValueError(f"cnr.pl.temporal_rule must be all | any | majority, got {rule!r}")
    for a in np.nonzero(K.top_n(np.where(np.isfinite(s), s, -np.inf), int(p["n_pos"])))[0]:
        if not elig[a]:
            continue
        v = [bool(sel[b]) for b in cps[a]]
        if not v or (rule == "all" and all(v)) or (rule == "any" and any(v)) or (rule == "majority" and
                                                                                  2 * sum(v) > len(v)):
            pl[a] = 1
    neg = (K.pct(s, kind) < float(p["neg_pct_max"])) & elig & (pl != 1)
    pl[neg] = 0
    return pl


def components(keys: list, pairs) -> dict:
    """key -> component id (0 = the component with the most images; ties: the smallest key) of the undirected graph."""
    par = {k: k for k in keys}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in pairs:
        if a in par and b in par:
            ra, rb = find(a), find(b)
            if ra != rb:
                par[max(ra, rb)] = min(ra, rb)
    groups = collections.defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)
    order = sorted(groups.values(), key=lambda v: (-len(v), min(v)))
    return {k: ci for ci, v in enumerate(order) for k in v}


def assign_folds(comp_of: dict, weight: dict, n_folds: int) -> dict:
    """Greedy: components by total weight (desc, ties: smaller id) to the currently lightest fold (ties: lower fold).
    -> key -> fold. A component is never split."""
    comp_w = collections.Counter()
    for k, ci in comp_of.items():
        comp_w[ci] += float(weight.get(k, 0.0))
    load = [0.0] * int(n_folds)
    fold_of_comp = {}
    for ci in sorted(comp_w, key=lambda x: (-comp_w[x], x)):
        f = min(range(int(n_folds)), key=lambda j: (load[j], j))
        fold_of_comp[ci] = f
        load[f] += comp_w[ci]
    return {k: fold_of_comp[ci] for k, ci in comp_of.items()}


def fold_pairs(c: dict) -> list:
    """Union of the verified pseudo-colour pairs of the adjacency searches in cnr.folds.adjacency."""
    out = set()
    for s_ in ccfg(c)["folds"]["adjacency"]:
        for a, b in K.load_adjacency(s_)["pairs"]:
            out.add(tuple(sorted((a, b))))
    return sorted(out)


def build_test(pal: np.ndarray, c: dict, workers: int) -> tuple:
    cc = ccfg(c)
    hw = cc["crop"]["out_hw"]
    base_path = K.resolve(c["paths"]["base"])
    base, _, _ = K.load_submission(base_path)
    pseudo = set(K.pseudo_test_keys())
    keys = [k for k in base if k in pseudo]                       # base key order, as s6v20_select.run
    if len(keys) != len(pseudo):
        raise SystemExit(f"{base_path}: {len(pseudo) - len(keys)} pseudo-colour IR keys missing")
    mods = K.pseudo_modules(base, keys)
    df = K.features_frame(mods, pal, workers, c)                  # exactly V20_select's features and ranking
    pl_cfg = cc["pl"]
    K.rank_frame(df, n=int(pl_cfg["sel_n"]))
    rd = c["neighbours"]["reading"]
    kind = c["select"].get("argsort_kind")
    df["wpeak_k"] = df[f"wpeak_k_{rd}"]
    for f in TAB:
        df[f"p_{f}"] = K.pct(df[f].to_numpy(), kind)
    df["pct_score"] = K.pct(df["score"].to_numpy(), kind)
    df["scored"] = np.isfinite(df["peak"].to_numpy())
    n = len(df)
    polys = {k: [m[1] for m in ms] for k, ms in mods.items()}
    row, a = {}, 0
    for k, ms in mods.items():
        for i in range(len(ms)):
            row[(k, i)] = a
            a += 1
    adjf = K.adjacent_frames(K.load_adjacency())                  # temporal.search (as V20_select / validation)
    corr = K.correspondences(polys, adjf, float(c["temporal"]["iou_same"]))
    cps = counterparts_of(corr, row, n)
    sel = df["sel"].to_numpy()
    df["n_cp"] = [len(v) for v in cps]
    df["n_cp_sel"] = [int(sum(bool(sel[b]) for b in v)) for v in cps]
    df["pl"] = (pseudo_labels(df["score"].to_numpy(), sel, df["scored"].to_numpy(), cps, pl_cfg, kind)
                if pl_cfg.get("enabled", True) else np.full(n, -1, np.int8))
    # cross-fit folds over the images: connected components of the adjacency graph are atomic
    pairs = fold_pairs(c)
    comp = components(keys, pairs)
    nmod = {k: len(ms) for k, ms in mods.items()}
    fold = assign_folds(comp, nmod, int(cc["folds"]["n"]))
    df["comp"] = df["key"].map(comp).astype(np.int64)
    df["fold"] = df["key"].map(fold).astype(np.int64)
    # crops on the real pseudo-colour test images
    wr = NpyWriter(TEST_CROPS, n, hw)
    ok = np.zeros(n, bool)
    med = np.full(n, np.nan)
    tasks = [(k, polys[k], pal, c) for k in keys]
    a = 0
    for it, (k, crops, ok_, med_) in enumerate(imap(_test_crop_worker, tasks, workers)):
        if k != keys[it]:
            raise RuntimeError(f"out-of-order result {k} != {keys[it]}")
        wr.put(a, crops)
        ok[a:a + len(crops)] = ok_
        med[a:a + len(crops)] = med_
        a += len(crops)
    wr.close()
    if a != n:
        raise RuntimeError(f"wrote {a} of {n} test modules")
    df["crop_ok"] = ok
    df["med_w"] = med
    df.insert(0, "row", np.arange(n, dtype=np.int64))
    folds = {"n_folds": int(cc["folds"]["n"]), "adjacency": list(cc["folds"]["adjacency"]),
             "pairs": [list(p_) for p_ in pairs],
             "fold_of": fold, "comp_of": comp,
             "fold_images": collections.Counter(fold.values()), "fold_modules": {
                 str(f): int(sum(nmod[k] for k in keys if fold[k] == f)) for f in range(int(cc["folds"]["n"]))},
             "components": {"n": len(set(comp.values())), "largest_images": sorted(collections.Counter(
                 comp.values()).values(), reverse=True)[:8]}}
    info = {"base": str(base_path), "base_sha256": sha256_file(base_path), "n_images": len(keys), "n_modules": n,
            "n_correspondences": len(corr), "n_sel": int(sel.sum()), "pairs": len(pairs)}
    return df, folds, info


def check_v20a(df, c: dict) -> dict:
    """The v20 top-850 must be hotspots in V20_select's replace file (same base, same ranking)."""
    p = K.resolve(c["paths"]["out_replace"])
    if not p.exists() or int(ccfg(c)["pl"]["sel_n"]) != int(c["select"]["n"]):
        return {"checked": False}
    sub, _, _ = K.load_submission(p)
    lab = {(k, j): o["label"] for k in df["key"].unique() for j, o in enumerate(sub.get(k, []))}
    hot = np.array([lab.get((k, int(j))) == "hotspot" for k, j in zip(df["key"], df["obj"])])
    sel = df["sel"].to_numpy()
    return {"checked": True, "sel_all_hot_in_v20a": bool(hot[sel].all()), "v20a_hot": int(hot.sum()),
            "v20a_hot_not_sel": int((hot & ~sel).sum())}


# ----------------------------------------------------------------------------- training pools / plans (CPU, pure)
def run_pool(run_id: str, sim, test, cc: dict) -> dict:
    """Row indices of one run. logo_G: sim rows of the OTHER groups (+ all test pseudo-labels when pl.in_logo), eval =
    the group's sim rows (copy 0). cf_fK: sim rows of ALL groups + pseudo-labels of the OTHER folds, eval = the fold's
    test rows. Rows with a failed crop never train."""
    kind, ident = parse_run(run_id)
    pl_on = bool(cc["pl"].get("enabled", True))
    s_ok = sim["crop_ok"].to_numpy(bool)
    hot = sim["hot"].to_numpy(bool)
    grp = sim["group"].to_numpy()
    t_ok = test["crop_ok"].to_numpy(bool)
    pl = test["pl"].to_numpy()
    fold = test["fold"].to_numpy()
    if kind == "logo":
        if ident not in set(grp):
            raise ValueError(f"{run_id}: group {ident} has no simulated module")
        tr_s = s_ok & (grp != ident)
        tr_t = t_ok & bool(pl_on and cc["pl"].get("in_logo", True))
        ev = np.nonzero(grp == ident)[0]
        ev_src = SRC_SIM
    else:
        if ident not in set(fold.tolist()):
            raise ValueError(f"{run_id}: fold {ident} is empty")
        tr_s = s_ok.copy()
        tr_t = t_ok & (fold != ident) & pl_on
        ev = np.nonzero(fold == ident)[0]
        ev_src = SRC_TEST
    return {"run": run_id, "kind": kind, "ident": ident,
            "sim_pos": np.nonzero(tr_s & hot)[0], "sim_neg": np.nonzero(tr_s & ~hot)[0],
            "pl_pos": np.nonzero(tr_t & (pl == 1))[0], "pl_neg": np.nonzero(tr_t & (pl == 0))[0],
            "eval": ev, "eval_src": ev_src}


def check_hygiene(pool: dict, sim, test, pairs) -> dict:
    """Raises when a LOGO run trains on a module of its held-out group, or a cross-fit run trains on a pseudo-label
    of its fold, of an image adjacent (any configured search) to its fold, or when a pair crosses two folds."""
    kind, ident = pool["kind"], pool["ident"]
    grp = sim["group"].to_numpy()
    tr_sim = np.concatenate([pool["sim_pos"], pool["sim_neg"]])
    tr_pl = np.concatenate([pool["pl_pos"], pool["pl_neg"]])
    keys_t = test["key"].to_numpy()
    fold_of = dict(zip(keys_t, test["fold"].to_numpy()))
    bad_pairs = [p for p in pairs if p[0] in fold_of and p[1] in fold_of and fold_of[p[0]] != fold_of[p[1]]]
    if bad_pairs:
        raise AssertionError(f"{len(bad_pairs)} adjacent pairs cross folds, e.g. {bad_pairs[0]}")
    if kind == "logo":
        if (grp[tr_sim] == ident).any():
            raise AssertionError(f"{pool['run']}: {(grp[tr_sim] == ident).sum()} held-out {ident} modules in training")
        if not (grp[pool["eval"]] == ident).all() or pool["eval_src"] != SRC_SIM:
            raise AssertionError(f"{pool['run']}: eval rows outside {ident}")
        return {"held_out_in_train": 0, "eval_rows": int(len(pool["eval"]))}
    fk = set(keys_t[test["fold"].to_numpy() == ident])
    nb = {b for a, b in pairs if a in fk} | {a for a, b in pairs if b in fk}
    tk = set(keys_t[tr_pl])
    if tk & fk:
        raise AssertionError(f"{pool['run']}: pseudo-labels of {len(tk & fk)} fold-{ident} images in training")
    if tk & nb:
        raise AssertionError(f"{pool['run']}: pseudo-labels of {len(tk & nb)} images adjacent to fold {ident} in "
                             f"training")
    if set(keys_t[pool["eval"]]) - fk or pool["eval_src"] != SRC_TEST:
        raise AssertionError(f"{pool['run']}: eval rows outside fold {ident}")
    return {"fold_images": len(fk), "adjacent_outside_fold": len(nb - fk), "pl_train_images": len(tk),
            "eval_rows": int(len(pool["eval"]))}


def _draw(rng, pool: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or len(pool) == 0:
        return np.zeros(0, np.int64)
    return rng.choice(pool, n, replace=n > len(pool)).astype(np.int64)


def epoch_plan(pool: dict, cc: dict, epoch: int, salt: int) -> dict:
    """Balanced, shuffled item arrays of one epoch (reproducible from seed / salt / epoch): every simulated hotspot x
    sim_pos_repeat (random training copy 1..n_train_copies), every pseudo-label positive x pl_pos_repeat, neg_ratio x
    as many negatives (a neg_pl_frac share from the pseudo-label negatives), random flips, tab keep-mask (modality
    dropout cnr.tab.drop). Fields: src (0 sim / 1 test), row, copy (0 for test rows), y, fh, fv, keep."""
    t = cc["train"]
    rng = np.random.default_rng([int(t["seed"]), int(salt), int(epoch)])
    sp = np.repeat(pool["sim_pos"], int(t["sim_pos_repeat"]))
    pp = np.repeat(pool["pl_pos"], int(t["pl_pos_repeat"]))
    n_neg = int(round(float(t["neg_ratio"]) * (len(sp) + len(pp))))
    frac = float(t["neg_pl_frac"]) if len(pool["pl_neg"]) else 0.0
    n_pl = int(round(frac * n_neg)) if len(pool["sim_neg"]) else n_neg
    sn = _draw(rng, pool["sim_neg"], n_neg - n_pl)
    pn = _draw(rng, pool["pl_neg"], n_pl)
    src = np.concatenate([np.full(len(sp), SRC_SIM), np.full(len(pp), SRC_TEST), np.full(len(sn), SRC_SIM),
                          np.full(len(pn), SRC_TEST)]).astype(np.int8)
    row = np.concatenate([sp, pp, sn, pn]).astype(np.int64)
    y = np.concatenate([np.ones(len(sp) + len(pp)), np.zeros(len(sn) + len(pn))]).astype(np.float32)
    n = len(row)
    n_tr = int(cc["sim"]["n_train_copies"])            # 0 training copies: the eval copy itself is trained on
    copy = np.where(src == SRC_SIM, rng.integers(1 if n_tr >= 1 else 0, n_tr + 1, n), 0).astype(np.int8)
    fl = bool(t.get("flips", True))
    fh = (rng.random(n) < 0.5) if fl else np.zeros(n, bool)
    fv = (rng.random(n) < 0.5) if fl else np.zeros(n, bool)
    keep = (rng.random(n) >= float(cc["tab"]["drop"])) if cc["tab"].get("enabled", True) else np.zeros(n, bool)
    perm = rng.permutation(n)
    return {"src": src[perm], "row": row[perm], "copy": copy[perm], "y": y[perm], "fh": fh[perm], "fv": fv[perm],
            "keep": keep[perm]}


def pool_sizes(pool: dict) -> dict:
    return {k: int(len(pool[k])) for k in ("sim_pos", "sim_neg", "pl_pos", "pl_neg", "eval")}


# ----------------------------------------------------------------------------- loading (train / eval)
def load_meta() -> tuple:
    for p in (SIM_META, TEST_META, FOLDS_JSON):
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run step C_data (python -B src/s6cnr_data.py)")
    return V.load_df(SIM_META), V.load_df(TEST_META), V.read_json(FOLDS_JSON)


class CropStore:
    """Memory-mapped crop arrays + tabular inputs; gather() assembles a batch in item order."""

    def __init__(self, sim, test, cc: dict):
        nc = n_copies(cc)
        self.sim = [np.load(sim_crops_path(cp), mmap_mode="r") for cp in range(nc)]
        self.test = np.load(TEST_CROPS, mmap_mode="r")
        if any(len(x) != len(sim) for x in self.sim) or len(self.test) != len(test):
            raise RuntimeError("crop arrays and meta tables differ in length - re-run step C_data")
        self.tab_sim = np.stack([sim[[f"p_{f}_c{cp}" for f in TAB]].to_numpy(np.float32) for cp in range(nc)])
        self.tab_test = test[[f"p_{f}" for f in TAB]].to_numpy(np.float32)

    def gather(self, src: np.ndarray, row: np.ndarray, copy: np.ndarray) -> tuple:
        n = len(row)
        x = np.empty((n,) + self.test.shape[1:], np.uint8)
        tab = np.empty((n, len(TAB)), np.float32)
        for s_, cp in sorted(set(zip(src.tolist(), copy.tolist()))):
            m = np.nonzero((src == s_) & (copy == cp))[0]
            r = row[m]
            o = np.argsort(r, kind="stable")
            arr = self.sim[cp] if s_ == SRC_SIM else self.test
            x[m[o]] = arr[r[o]]
            tab[m] = self.tab_sim[cp][r] if s_ == SRC_SIM else self.tab_test[r]
        return x, tab


# ----------------------------------------------------------------------------- main
def manifest_pools(sim, test, cc: dict, pairs) -> dict:
    out = {}
    for rid in run_ids(cc):
        pool = run_pool(rid, sim, test, cc)
        hyg = check_hygiene(pool, sim, test, pairs)
        plan = epoch_plan(pool, cc, 0, stable_salt("cnr", rid))
        out[rid] = {**pool_sizes(pool), "hygiene": hyg, "items_per_epoch": int(len(plan["row"])),
                    "items_total": int(len(plan["row"]) * int(cc["train"]["epochs"]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    c = K.cfg()
    cc = ccfg(c)
    w = a.workers or K.workers_default()
    pal = K.load_palette()
    CACHE.mkdir(parents=True, exist_ok=True)
    sim = build_sim(pal, c, w)
    chk = check_eval_copy(sim, c)
    log(f"(1) eval copy vs V20_validate features: {chk}")
    if chk.get("checked") and not chk["identical"]:
        raise SystemExit("copy 0 does not reproduce the doc-8.4 simulator features of V20_validate - not using it")
    V.save_df(sim, SIM_META)
    t1 = time.time()
    test, folds, info = build_test(pal, c, w)
    v20a = check_v20a(test, c)
    log(f"(2) test: {info}; V20a check {v20a}")
    V.save_df(test, TEST_META)
    V.write_json(FOLDS_JSON, K.nan_to_none(folds))
    pairs = [tuple(p_) for p_ in folds["pairs"]]
    pools = manifest_pools(sim, test, cc, pairs)
    nc = n_copies(cc)
    per_group = {g: {"modules": int((sim["group"] == g).sum()), "hot": int(sim.loc[sim["group"] == g, "hot"].sum()),
                     "images": int(sim.loc[sim["group"] == g, "key"].nunique())} for g in sorted(sim["group"].unique())}
    pl = test["pl"].to_numpy()
    man = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cc,
           "sim": {"n_modules": int(len(sim)), "n_hot": int(sim["hot"].sum()), "n_images": int(sim["key"].nunique()),
                   "n_copies": nc, "crop_fail": int((~sim["crop_ok"]).sum()), "per_group": per_group,
                   "eval_copy_check": chk,
                   "train_copy_params": {p_: [float(np.nanmin(sim[[f"{p_}_c{cp}" for cp in range(1, nc)]].to_numpy())),
                                               float(np.nanmax(sim[[f"{p_}_c{cp}" for cp in range(1, nc)]].to_numpy()))]
                                         for p_ in ("lo", "hi", "q")} if nc > 1 else {}},
           "test": {**info, "crop_fail": int((~test["crop_ok"]).sum()), "unscored": int((~test["scored"]).sum()),
                    "pl_pos": int((pl == 1).sum()), "pl_neg": int((pl == 0).sum()), "pl_ignored": int((pl == -1).sum()),
                    "pl_pos_with_counterparts": int(((pl == 1) & (test["n_cp"] > 0)).sum()),
                    "top_n_pos_dropped_by_temporal_rule": int(int(cc["pl"]["n_pos"]) - (pl == 1).sum()),
                    "pl_by_fold": {str(f): {"pos": int(((pl == 1) & (test["fold"] == f)).sum()),
                                            "neg": int(((pl == 0) & (test["fold"] == f)).sum()),
                                            "modules": int((test["fold"] == f).sum()),
                                            "images": int(test.loc[test["fold"] == f, "key"].nunique())}
                                   for f in range(int(cc["folds"]["n"]))},
                    "v20a_check": v20a},
           "folds": {k_: folds[k_] for k_ in ("n_folds", "adjacency", "fold_images", "fold_modules", "components")},
           "pools": pools,
           "bytes": {"sim": int(sum(sim_crops_path(cp).stat().st_size for cp in range(nc))),
                     "test": int(TEST_CROPS.stat().st_size)},
           "sec": {"sim": round(t1 - t0, 1), "test": round(time.time() - t1, 1)}}
    V.write_json(MANIFEST, K.nan_to_none(man))
    log(f"(2) pseudo-labels: pos {man['test']['pl_pos']} (top {cc['pl']['n_pos']}, "
        f"{man['test']['pl_pos_with_counterparts']} with counterparts) neg {man['test']['pl_neg']} ignored "
        f"{man['test']['pl_ignored']}; folds {man['folds']['fold_modules']} modules, components "
        f"{man['folds']['components']}")
    for rid, p_ in pools.items():
        log(f"    {rid}: sim pos/neg {p_['sim_pos']}/{p_['sim_neg']}, pl pos/neg {p_['pl_pos']}/{p_['pl_neg']}, eval "
            f"{p_['eval']}, {p_['items_per_epoch']} items/epoch x {cc['train']['epochs']}")
    log(f"C_data done -> {CACHE} ({sum(man['bytes'].values()) / 2 ** 30:.2f} GiB) [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
