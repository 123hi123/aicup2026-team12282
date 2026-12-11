# -*- coding: utf-8 -*-
"""CPU unit tests of src/v2_corner.py and src/s2v2_candidates.py (SCHEMAS_V2.md section 6.3, WP-D): corner
consensus, edge refinement, corner metrics, the inherited EO re-fusion rule and the IR per-image fusion on synthetic
quads (no dataset, no detector output).

    python tests/test_v2_corner.py      # or: python -m pytest -q tests/test_v2_corner.py
"""
import _env

ROOT = _env.setup()

import v2common as V  # noqa: E402

import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2_corner as VC  # noqa: E402
import s2v2_candidates as SCV  # noqa: E402
import stage2_candidates as SC1  # noqa: E402

C = V.C
BASE = np.array([[100.0, 80.0], [220.0, 80.0], [220.0, 150.0], [100.0, 150.0]])


def P(**over):
    p = VC.default_params()
    p.update(over)
    return p


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def corner_err(q, ref=BASE):
    return float(np.linalg.norm(C.order_quad(q) - C.order_quad(ref), axis=1).mean())


def wmean(A, w):
    return (A * w[:, None, None]).sum(0) / w.sum()


# ----------------------------------------------------------------------------- consensus
def test_defaults_match_contract():
    p = VC.default_params()
    assert p["trim_k"] == 2.5 and p["trim_max_frac"] == 0.4 and p["min_n_trim"] == 3 and p["min_iou_ref"] == 0.9
    assert p["min_member_area"] == 1.0 and set(p["arch_w"]) == {"seg", "obb", "obbg"}


def test_wmedian():
    x = np.array([1.0, 2.0, 3.0, 10.0])
    assert VC._wmedian(x, np.ones(4)) == 2.5                     # equal weights = np.median
    assert VC._wmedian(x[:3], np.ones(3)) == 2.0
    assert VC._wmedian(x, np.array([1.0, 1.0, 1.0, 10.0])) == 10.0
    m = VC._wmedian(np.stack([x, x[::-1]], axis=1), np.ones(4))
    assert m.shape == (2,) and np.allclose(m, 2.5)


def test_consensus_rejects_outliers():
    """20 jittered copies (sigma 0.5 px) + 3 outliers shifted 6 px: consensus < 0.25 px, weighted mean > 0.6 px."""
    rng = np.random.default_rng(7)
    A = np.concatenate([BASE[None] + rng.normal(0, 0.5, (20, 4, 2)), BASE[None] + np.array([6.0, 0.0]) + np.zeros((3, 4, 2))])
    conf = np.full(23, 0.9)
    src = np.arange(23)
    br = np.array(["seg", "obb", "obbg"] * 8)[:23]
    ref = wmean(A, conf)
    q, info = VC.consensus(A, conf, src, br, ref, P())
    assert corner_err(ref) > 0.6, corner_err(ref)
    assert corner_err(q) < 0.25, corner_err(q)
    assert info["n_src"] == 23 and info["n_trim"] == 3 and not info["used_ref"]
    assert 0.3 < info["corner_mad_px"] < 1.5
    assert np.allclose(q, C.order_quad(q))                       # ordered output


def test_consensus_four_members_trim_at_most_one():
    A = np.stack([BASE, BASE + 0.1, BASE + [9.0, 0.0], BASE + [0.0, 9.0]])
    q, info = VC.consensus(A, np.full(4, 0.9), np.arange(4), np.array(["seg", "seg", "obb", "obb"]), BASE + 2.0,
                           P(min_iou_ref=0.0))
    assert info["n_trim"] <= 1, info                             # trim_max_frac 0.4: dropping 2 of 4 is refused
    # ... and exactly the nearest dropped member was re-admitted at every corner (not all of them)
    one = VC.consensus(np.stack([BASE, BASE + 0.1, BASE - 0.1, BASE + [9.0, 0.0]]), np.full(4, 0.9), np.arange(4),
                       np.array(["seg"] * 4), BASE, P())
    assert one[1]["n_trim"] == 1 and corner_err(one[0]) < 0.1


def test_consensus_small_n_is_weighted_mean():
    rng = np.random.default_rng(1)
    A = BASE[None] + rng.normal(0, 1.0, (2, 4, 2))
    conf = np.array([0.9, 0.3])
    q, info = VC.consensus(A, conf, np.arange(2), np.array(["seg", "obb"]), wmean(A, conf), P(min_n_trim=3))
    assert np.allclose(q, C.order_quad(wmean(A, conf)), atol=1e-9) and info["n_trim"] == 0
    # trim_k = inf: also the plain weighted mean, whatever n
    A = np.concatenate([BASE[None] + rng.normal(0, 0.5, (6, 4, 2)), BASE[None] + 5.0])
    conf = np.linspace(0.5, 0.9, 7)
    q, info = VC.consensus(A, conf, np.arange(7), np.array(["seg"] * 7), wmean(A, conf), P(trim_k=math.inf,
                                                                                         min_iou_ref=0.0))
    assert np.allclose(q, C.order_quad(wmean(A, conf)), atol=1e-9) and info["n_trim"] == 0


def test_consensus_weights():
    A = np.stack([BASE, BASE + [4.0, 0.0]])
    br = np.array(["seg", "obb"])
    q, _ = VC.consensus(A, np.array([0.5, 0.5]), np.arange(2), br, BASE, P(arch_w={"seg": 3.0, "obb": 1.0, "obbg": 1.0}))
    assert np.allclose(q, C.order_quad(BASE + [1.0, 0.0]))
    q, _ = VC.consensus(A, np.array([0.9, 0.3]), np.arange(2), br, BASE, P(weight_pow=2.0))
    assert np.allclose(q, C.order_quad(BASE + [4.0 * 0.09 / 0.9, 0.0]))


def test_consensus_drops_degenerate_and_duplicate_members():
    deg = np.array([[100.0, 80.0], [100.2, 80.0], [100.2, 80.2], [100.0, 80.2]])     # area 0.04 < 1
    nan = np.full((4, 2), np.nan)
    A = np.stack([BASE, BASE + 0.2, deg, nan])
    q, info = VC.consensus(A, np.array([0.9, 0.9, 0.99, 0.99]), np.arange(4), np.array(["seg"] * 4), BASE, P())
    assert info["n_src"] == 2 and corner_err(q, BASE + 0.1) < 1e-9
    # rep_per_source: the same source twice (multi-label NMS) counts once, with its best conf
    A = np.stack([BASE, BASE, BASE + [3.0, 0.0]])
    q, info = VC.consensus(A, np.array([0.9, 0.2, 0.9]), np.array([0, 0, 1]), np.array(["seg", "seg", "obb"]), BASE, P())
    assert info["n_src"] == 2 and np.allclose(q, C.order_quad(BASE + [1.5, 0.0]))
    q, info = VC.consensus(A, np.array([0.9, 0.9, 0.9]), np.array([0, 0, 1]), np.array(["seg", "seg", "obb"]), BASE,
                           P(rep_per_source=False, trim_k=math.inf))
    assert info["n_src"] == 3 and np.allclose(q, C.order_quad(BASE + [1.0, 0.0]))
    # nothing left -> the reference
    q, info = VC.consensus(np.stack([deg, nan]), np.array([0.9, 0.9]), np.arange(2), np.array(["seg"] * 2), BASE, P())
    assert info["used_ref"] and info["n_src"] == 0 and np.allclose(q, BASE)
    q, info = VC.consensus(np.zeros((0, 4, 2)), np.zeros(0), np.zeros(0, int), np.zeros(0, str), BASE, P())
    assert info["used_ref"] and np.allclose(q, BASE)
    raises(ValueError, VC.consensus, A, np.ones(2), np.arange(3), np.array(["seg"] * 3), BASE, P())


def test_consensus_falls_back_to_ref():
    A = BASE[None] + np.array([30.0, 0.0]) + np.zeros((5, 4, 2))                 # IoU(Q, ref) = 0.6 < 0.9
    q, info = VC.consensus(A, np.full(5, 0.9), np.arange(5), np.array(["seg"] * 5), BASE, P(min_iou_ref=0.9))
    assert info["used_ref"] and np.allclose(q, BASE)
    q, info = VC.consensus(A, np.full(5, 0.9), np.arange(5), np.array(["seg"] * 5), BASE, P(min_iou_ref=0.5))
    assert not info["used_ref"] and np.allclose(q, BASE + [30.0, 0.0])
    # a bow-tie (non-convex) consensus is never returned
    bow = np.array([[100.0, 80.0], [220.0, 150.0], [220.0, 80.0], [100.0, 150.0]])
    assert not VC.is_convex(bow) and VC.is_convex(BASE)
    # the unordered reference comes back ordered
    q, info = VC.consensus(np.zeros((0, 4, 2)), np.zeros(0), np.zeros(0, int), np.zeros(0, str), np.roll(BASE, 2, 0), P())
    assert np.allclose(q, BASE)


# ----------------------------------------------------------------------------- edge refinement
def rect_image(x0=100, y0=80, x1=219, y1=149, bright=200.0, dark=30.0, shape=(256, 320)):
    """Bright pixels x0..x1, y0..y1 (inclusive): the grey-level edge sits half a pixel outside them."""
    img = np.full(shape, dark, np.float32)
    img[y0:y1 + 1, x0:x1 + 1] = bright
    true = np.array([[x0 - 0.5, y0 - 0.5], [x1 + 0.5, y0 - 0.5], [x1 + 0.5, y1 + 0.5], [x0 - 0.5, y1 + 0.5]])
    return img, true


def test_edge_refine_recovers_inward_shift():
    img, true = rect_image()
    e = VC.edge_params()
    shrunk = true + np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])   # every edge 1 px inside
    q, sh = VC.edge_refine(shrunk, img, e)
    assert np.abs(sh - 1.0).max() <= 0.25, sh
    assert np.abs(q - true).max() <= 0.25, q - true
    # an exact quad stays. So does a quad 1 px too LARGE: with inner_px 2.0 / outer_px 0.5 the response is already
    # maximal while the edge lies up to inner_px - outer_px - 1 px outside the grey-level edge (the operator only
    # pulls edges OUT of the module, it never shrinks a quad that still straddles the seam)
    q0, sh0 = VC.edge_refine(true, img, e)
    assert np.all(sh0 == 0) and np.allclose(q0, true)
    grown = true - np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    q1, sh1 = VC.edge_refine(grown, img, e)
    assert np.all(sh1 == 0) and np.allclose(q1, grown)
    # a symmetric operator (inner_px = outer_px = 0.5) corrects both directions
    q3, sh3 = VC.edge_refine(grown, img, dict(e, inner_px=0.5))
    assert np.abs(sh3 + 1.0).max() <= 0.25 and np.abs(q3 - true).max() <= 0.25, (sh3, q3)
    # uint8 input and a rotated corner order give the same geometry
    q2, sh2 = VC.edge_refine(np.roll(shrunk, 1, axis=0), img.astype(np.uint8), e)
    assert np.allclose(q2, q) and np.allclose(np.sort(sh2), np.sort(sh))


def test_edge_refine_flat_image_and_guards():
    e = VC.edge_params()
    flat = np.full((256, 320), 120.0, np.float32)
    q, sh = VC.edge_refine(BASE, flat, e)
    assert np.all(sh == 0) and np.allclose(q, BASE)
    img, true = rect_image()
    shrunk = true + np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    q, sh = VC.edge_refine(shrunk, img, dict(e, enable=False))
    assert np.all(sh == 0) and np.allclose(q, shrunk)
    q, sh = VC.edge_refine(shrunk, img, dict(e, min_gain=1e6))                   # gain never reached
    assert np.all(sh == 0) and np.allclose(q, shrunk)
    q, sh = VC.edge_refine(shrunk, img, dict(e, min_side_px=1000.0))             # every side too short
    assert np.all(sh == 0)
    # a low-contrast seam (1 grey level) is below min_gain = 2
    low, _ = rect_image(bright=121.0, dark=120.0)
    assert np.all(VC.edge_refine(shrunk, low, e)[1] == 0)
    # degenerate input comes back untouched, a quad at the image border does not crash
    deg = np.array([[5.0, 5.0], [5.0, 5.0], [6.0, 6.0], [5.0, 6.0]])
    assert np.all(VC.edge_refine(deg, img, e)[1] == 0)
    edge_q = np.array([[-3.0, -3.0], [60.0, -3.0], [60.0, 40.0], [-3.0, 40.0]])
    VC.edge_refine(edge_q, img, e)
    raises(ValueError, VC.edge_refine, BASE, np.zeros((8, 8, 3), np.float32), e)


def test_luma_and_corner_metrics():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 100, 200, 50
    assert np.allclose(VC.luma(rgb), 0.299 * 100 + 0.587 * 200 + 0.114 * 50)
    m = VC.corner_metrics(BASE, BASE)
    assert m["corner_px"] == 0 and m["iou"] == 1.0 and m["r"] == 1.0 and m["area_ratio"] == 1.0
    m = VC.corner_metrics(np.roll(BASE + [3.0, 4.0], 2, axis=0), BASE)           # cyclic order is irrelevant
    assert abs(m["corner_px"] - 5.0) < 1e-9 and abs(m["corner_px_max"] - 5.0) < 1e-9
    big = C.scale_poly(BASE, 1.1)
    m = VC.corner_metrics(big, BASE)
    assert abs(m["area_ratio"] - 1.21) < 1e-9 and abs(m["iou"] - 1 / 1.21) < 1e-9 and abs(m["r"] - 1 / 1.21) < 1e-9
    small = C.scale_poly(BASE, 0.9)
    m = VC.corner_metrics(small, BASE)                                           # r punishes missing GT area twice
    assert abs(m["iou"] - 0.81) < 1e-9 and abs(m["r"] - 0.81 * 0.81) < 1e-9
    m = VC.corner_metrics(np.full((4, 2), np.nan), BASE)
    assert m["r"] == 0.0 and math.isnan(m["corner_px"])


def test_params_roundtrip():
    p = P(trim_k=math.inf)
    e = VC.encode_params(p)
    assert e["trim_k"] == "inf" and json.loads(json.dumps(e))["trim_k"] == "inf"
    assert math.isinf(VC.decode_params(e)["trim_k"])
    assert VC.load_params("IR") == VC.default_params()           # no study file -> defaults
    path = VC.params_path("EO")
    V.write_json(path, {"params": VC.encode_params(P(trim_k=math.inf, weight_pow=2.0))})
    try:
        q = VC.load_params("EO")
        assert math.isinf(q["trim_k"]) and q["weight_pow"] == 2.0 and q["min_iou_ref"] == 0.9
        assert VC.load_params("IR")["trim_k"] == 2.5
        V.write_json(path, {"oops": 1})
        raises(KeyError, VC.load_params, "EO")
    finally:
        path.unlink()
    raises(ValueError, VC.load_params, "XX")


# ----------------------------------------------------------------------------- EO re-fusion
def eo_rows(stray_conf=0.015, joiner=True, seed=3):
    """Three modules x 4 v1 sources (fold 2; obb rows first, then seg: the v1 file order) + an isolated stray row
    below min_score + (joiner) a low-conf row overlapping module 0."""
    rng = np.random.default_rng(seed)
    mods = [BASE, BASE + [130.0, 0.0], BASE + [260.0, 0.0]]
    recs = []
    for arch in ("obb", "seg"):
        for tta in ("hflip", "none"):
            for mi, q in enumerate(mods):
                recs.append({"fold": 2, "arch": arch, "tta": tta, "label": "solar_panel",
                             "conf": float(0.9 + 0.01 * mi + rng.uniform(0, 0.005)),
                             "poly": json.dumps((q + rng.normal(0, 0.6, (4, 2))).tolist())})
            recs.append({"fold": 2, "arch": arch, "tta": tta, "label": "crack", "conf": 0.6 if arch == "seg" else 0.1,
                         "poly": recs[-1]["poly"]})                       # multi-label row on module 2
    if stray_conf is not None:
        recs.append({"fold": 2, "arch": "seg", "tta": "none", "label": "crack", "conf": stray_conf,
                     "poly": json.dumps((BASE + [0.0, 200.0]).tolist())})
    if joiner:
        recs.append({"fold": 2, "arch": "seg", "tta": "none", "label": "crack", "conf": 0.015,
                     "poly": json.dumps((BASE + [14.0, 9.0]).tolist())})
    return pd.DataFrame(recs)


def v1_like_candidates(rows, min_score=0.02, fuse_iou=0.5):
    """What v1 process_image stored: fuse over ALL rows, then the min_score drop, ordered by max conf."""
    quads = np.stack([np.asarray(json.loads(p)) for p in rows["poly"]])
    conf = rows["conf"].to_numpy(np.float64)
    assign, fused, _ = SC1.fuse(quads, conf, fuse_iou)
    out = []
    for k in range(len(fused)):
        m = np.nonzero(assign == k)[0]
        if conf[m].max() < min_score:
            continue
        an = rows["label"].to_numpy()[m] != "solar_panel"
        out.append({"poly": C.poly_to_json(C.order_quad(fused[k])), "f_conf_max": float(conf[m].max()),
                    "f_anom_seg": float(conf[m][an & (rows["arch"].to_numpy()[m] == "seg")].max(initial=0.0)),
                    "f_anom_obb": float(conf[m][an & (rows["arch"].to_numpy()[m] == "obb")].max(initial=0.0)),
                    "n_src_total": 4, "f_vote": 1.0})
    out.sort(key=lambda r: -r["f_conf_max"])
    df = pd.DataFrame(out)
    df.insert(0, "cand_id", np.arange(len(df)))
    return df, len(fused)


def test_eo_refuse_drops_low_conf_cluster_after_fusing():
    rows = eo_rows()
    v1, n_clusters = v1_like_candidates(rows)
    assert n_clusters == 4 and len(v1) == 3                      # the stray row DID form a cluster, dropped afterwards
    df, fb = SCV.eo_refuse_image(rows, v1, V.cfg())
    assert not fb and len(df) == 3 and not df["geom_fallback"].any()
    assert (df["poly_mean"] == v1["poly"]).all() and (df["cand_id"] == v1["cand_id"]).all()   # v1 verbatim
    assert (df["f_vote"] == 1.0).all() and (df["f_anom_obbg"] == 0.0).all() and df["f_gray_iou"].isna().all()
    assert (df["poly_er"] == df["poly"]).all() and (df["er_shift"] == 0).all()                # no image -> no refinement
    for pm, p in zip(df["poly_mean"], df["poly"]):
        assert C.poly_iou(C.poly_from_json(pm), C.poly_from_json(p)) > 0.95
    # f_det_n: module 2 has crack support 0.6 from both seg sources (>= 0.25) and 0.1 from obb (< 0.25)
    assert sorted(df["f_det_n"].tolist()) == [0.0, 0.0, 1.0]
    # pre-filtering conf < min_score would change the geometry: the 0.015 row is a member of module 0's cluster
    keep = rows[rows["conf"] >= 0.02].reset_index(drop=True)
    v1_pre, n_pre = v1_like_candidates(keep)
    assert n_pre == 3
    d = max(np.abs(C.poly_from_json(a) - C.poly_from_json(b)).max() for a, b in zip(v1["poly"], v1_pre["poly"]))
    assert d > 1e-4, d
    # ... so re-fusing the pre-filtered rows no longer reproduces the stored v1 quads bit for bit
    q_all = SCV._eo_fuse(rows, v1, {"fuse_iou": 0.5, "min_score": 0.02})
    assert q_all["matched"] and len(q_all["pairs"]) == 3
    exact = [np.abs(C.order_quad(q_all["fused"][k]) - C.poly_from_json(v1["poly"][vi])).max() for vi, _, k in q_all["pairs"]]
    assert max(exact) < 1e-9


def test_eo_refuse_mismatch_falls_back_for_the_whole_image():
    rows = eo_rows()
    v1, _ = v1_like_candidates(rows)
    df, fb = SCV.eo_refuse_image(rows, v1.iloc[:2], V.cfg())      # v1 has one candidate fewer -> count mismatch
    assert fb and df["geom_fallback"].all() and len(df) == 2
    assert (df["poly"] == df["poly_mean"]).all() and (df["poly_er"] == df["poly_mean"]).all()
    assert "clusters vs" in df.attrs["why"]
    moved = v1.copy()
    moved.loc[1, "poly"] = C.poly_to_json(C.poly_from_json(moved.loc[1, "poly"]) + [40.0, 0.0])   # IoU < 0.9
    df, fb = SCV.eo_refuse_image(rows, moved, V.cfg())
    assert fb and (df["poly"] == moved["poly"]).all()
    # an image without raw polygons and without v1 candidates is consistent, not a fallback
    df, fb = SCV.eo_refuse_image(rows.iloc[:0], v1.iloc[:0], V.cfg())
    assert not fb and len(df) == 0
    # with an image the edge-refined quad is produced for matched rows
    img = np.full((512, 640), 30.0, np.float32)
    for q in (BASE, BASE + [130.0, 0.0], BASE + [260.0, 0.0]):
        img[int(q[0, 1]) - 1:int(q[2, 1]) + 2, int(q[0, 0]) - 1:int(q[1, 0]) + 2] = 200.0   # 1.5 px larger
    df, fb = SCV.eo_refuse_image(rows, v1, V.cfg(), img_gray=img)
    assert not fb and (df["er_shift"] >= 0).all() and len(set(df["poly_er"]) - set(df["poly"])) >= 1


# ----------------------------------------------------------------------------- IR per-image fusion
def ir_job(which="oof", folds=(0,), heldout=None, seed=5):
    rng = np.random.default_rng(seed)
    mods = [BASE, BASE + [130.0, 0.0]]
    sources = [(f, b, t) for f in folds for b in V.BRANCHES for t in ("none", "hflip")]
    Q, S, L, CF = [], [], [], []
    for si, (f, b, t) in enumerate(sources):
        for mi, q in enumerate(mods):
            jq = q + rng.normal(0, 0.5, (4, 2))
            Q.append(jq); S.append(si); L.append(0); CF.append(0.9 + 0.01 * mi)
            if mi == 1:                                       # module 1 is a hotspot for seg/obb; obbg only in fold 1
                a = {"seg": 0.6, "obb": 0.8, "obbg": 0.7 if f == 1 else 0.0}[b]
                if a > 0:
                    Q.append(jq); S.append(si); L.append(1); CF.append(a)
        Q.append(BASE + [0.0, 200.0] + rng.normal(0, 0.3, (4, 2))); S.append(si); L.append(0); CF.append(0.015)
    gt = [{"label": "solar_panel", "points": mods[0].tolist()},
          {"label": "hotspot", "points": mods[1].tolist(), "cause": "hotspot_0"}] if which == "oof" else None
    return {"key": f"{'train' if which == 'oof' else 'test'}/IR/image/x.jpg", "split": "train" if which == "oof" else "test",
            "mod": "IR", "stem": "x", "view": "orig", "domain": "IR_gray", "round": 1,
            "fold": folds[0] if which == "oof" else -1, "sources": sources, "quads": np.array(Q), "src": np.array(S),
            "cls": np.array(L), "conf": np.array(CF), "corner": VC.default_params(), "edge": VC.edge_params(),
            "cand": SCV.cand_cfg(), "heldout_fold": heldout, "gt": gt}


class patched_images:
    """V.load_mask / V.load_ir stand-ins (the temp tree has no caches)."""

    def __enter__(self):
        self.old = (V.load_mask, V.load_ir)
        V.load_mask = lambda split, mod, stem: np.ones((512, 640), bool)
        V.load_ir = lambda kind, split, stem: np.full((512, 640), 90, np.uint8)
        return self

    def __exit__(self, *a):
        V.load_mask, V.load_ir = self.old


def test_ir_process_image_oof():
    with patched_images():
        rows = SCV.process_image(ir_job())
    df = SCV.typed_frame(rows, "oof")
    assert list(df.columns) == SCV.CAND_COLS + SCV.OOF_COLS
    assert len(df) == 2, len(df)                                 # the conf 0.015 rows are dropped BEFORE fusing
    assert df["cand_id"].tolist() == [0, 1] and (df["fold"] == 0).all() and (df["fold_src"] == "strict").all()
    assert (df["n_src"] == 6).all() and (df["n_src_total"] == 6).all() and (df["f_vote"] == 1.0).all()
    hot = df.iloc[0]                                             # module 1 has the higher panel conf -> cand_id 0
    assert abs(hot["f_anom_seg"] - 0.6) < 1e-9 and abs(hot["f_anom_obb"] - 0.8) < 1e-9 and hot["f_anom_obbg"] == 0.0
    assert hot["f_det_n"] == 2.0 and abs(hot["f_max_anom"] - 0.8) < 1e-9 and hot["f_n_raw"] == 10
    assert hot["gt_label"] == "hotspot" and hot["gt_cause"] == "hotspot_0" and hot["gt_idx"] == 1 and hot["gt_iou"] > 0.9
    pan = df.iloc[1]
    assert pan["f_det_n"] == 0.0 and pan["f_max_anom"] == 0.0 and pan["gt_label"] == "solar_panel"
    assert (df["f_panel_seg"] > 0.89).all() and (df["f_src_obbg"] == 1.0).all()
    assert df["f_arch_iou"].between(0.9, 1.0).all() and df["f_gray_iou"].between(0.9, 1.0).all()
    assert (df["mask_frac"] == 1.0).all() and not df["pl_heldout"].any() and (df["round"] == 1).all()
    assert not df["geom_fallback"].any() and (df["er_shift"] == 0).all()        # flat image: nothing to refine
    for c in ("poly", "poly_mean", "poly_er"):
        for s in df[c]:
            assert C.poly_area(C.poly_from_json(s)) > 1000
    assert df["cand_id"].dtype == np.int64 and df["geom_fallback"].dtype == bool and df["f_vote"].dtype == np.float64
    # an image without raw polygons yields no rows; the empty table keeps the schema
    j = ir_job()
    j.update(quads=np.zeros((0, 4, 2)), src=np.zeros(0, int), cls=np.zeros(0, int), conf=np.zeros(0))
    with patched_images():
        assert SCV.process_image(j) == []
    assert json.loads(json.dumps(SCV.table_counts(df))) == {"IR/orig": 2} and SCV.table_counts(df.iloc[:0]) == {}
    e = SCV.typed_frame([], "test")
    assert list(e.columns) == SCV.CAND_COLS and e["cand_id"].dtype == np.int64 and e["pl_heldout"].dtype == bool


def test_ir_test_features_are_fold_means_and_heldout():
    with patched_images():
        allm = SCV.typed_frame(SCV.process_image(ir_job("test", folds=(0, 1))), "test")
        held = SCV.typed_frame(SCV.process_image(ir_job("test", folds=(0, 1), heldout=1)), "test")
        miss = SCV.typed_frame(SCV.process_image(ir_job("test", folds=(0, 1), heldout=3)), "test")
    assert len(allm) == 2 and (allm["n_src_total"] == 12).all() and (allm["fold"] == -1).all()
    a, h = allm.iloc[0], held.iloc[0]
    assert abs(a["f_anom_obbg"] - 0.35) < 1e-9                   # mean over the two fold models (0.0 and 0.7)
    assert abs(a["f_det_n"] - 2.5) < 1e-9                        # 2 branches in fold 0, 3 in fold 1
    assert abs(h["f_anom_obbg"] - 0.7) < 1e-9 and h["f_det_n"] == 3.0            # held-out fold model 1 only
    assert h["pl_heldout"] and not a["pl_heldout"]
    assert h["poly"] == a["poly"] and h["f_conf_max"] == a["f_conf_max"]         # geometry / ranking: all sources
    assert not miss["pl_heldout"].any() and abs(miss.iloc[0]["f_anom_obbg"] - 0.35) < 1e-9   # no such model: all
    assert "gt_idx" not in allm.columns


def test_ir_disagreement_features_use_the_mean_quad():
    """Regression: corner_std / f_mean_iou of an OOF cluster are measured against the model's conf-weighted MEAN
    quad (v1 rule, the reference a test cluster gets per fold model), not against the consensus quad."""
    j = ir_job()
    j["quads"] = j["quads"].copy()
    j["quads"][0] += [7.0, 5.0]                                   # one source of module 0 is an outlier -> trimmed
    with patched_images():
        df = SCV.typed_frame(SCV.process_image(j), "oof")
    r = df[df["gt_label"] == "solar_panel"].iloc[0]              # module 0
    pm, pc = C.poly_from_json(r["poly_mean"]), C.poly_from_json(r["poly"])
    assert r["n_trim"] >= 1 and np.abs(pm - pc).max() > 0.3      # the consensus really differs from the mean
    ok = j["conf"] >= 0.02
    mem = [i for i in np.flatnonzero(ok) if C.poly_iou(j["quads"][i], pm) > 0.5]
    assert len(mem) == 6 and len({int(j["src"][i]) for i in mem}) == 6

    def feats(ref):
        reps = np.stack([SC1.align_to(j["quads"][i], ref) for i in mem])
        d2 = ((reps - ref[None]) ** 2).sum(axis=2).mean(axis=1)
        cs = math.sqrt(d2.mean()) / math.sqrt(C.poly_area(ref))
        w = j["conf"][mem]
        return cs, float((SC1.iou_1n(ref, reps) * w).sum() / w.sum())

    cs_mean, mi_mean = feats(pm)
    cs_cons, mi_cons = feats(pc)
    assert abs(cs_mean - cs_cons) > 1e-5                         # the two references are distinguishable here
    assert abs(r["corner_std"] - cs_mean) < 1e-6 and abs(r["f_mean_iou"] - mi_mean) < 1e-6, (r["corner_std"], cs_mean)
    # the same cluster seen as a test cluster of ONE fold model gets identical disagreement features
    t = ir_job("test", folds=(0,))
    t["quads"] = j["quads"]
    with patched_images():
        dt = SCV.typed_frame(SCV.process_image(t), "test")
    rt = dt.iloc[int(np.argmax([C.poly_iou(C.poly_from_json(x), pm) for x in dt["poly_mean"]]))]
    assert abs(rt["corner_std"] - r["corner_std"]) < 1e-12 and abs(rt["f_mean_iou"] - r["f_mean_iou"]) < 1e-12


def _fake_part(which, round, n=2, cand0=0):
    rows = [{c: 0.0 for c in SCV.CAND_COLS} for _ in range(n)]
    for i, r in enumerate(rows):
        r.update(key=C.key_of("test", "IR", "t0"), split="test", mod="IR", stem="t0", view="orig", domain="IR_gray",
                 cand_id=cand0 + i, fold=-1, fold_src="strict", poly=C.poly_to_json(BASE), poly_mean=C.poly_to_json(BASE),
                 poly_er=C.poly_to_json(BASE), geom_fallback=False, pl_heldout=False, round=round)
    V.save_df(SCV.typed_frame(rows, which), SCV.part_path(which, "IR", round, "orig"))


def test_merge_is_idempotent_and_stale_tables_are_reported():
    """Regression: `merge` must not rewrite an up-to-date table (Stage 3 keys its resume on the file), and a
    table older than one of its parts (study / fuse redone afterwards) must keep STAGE_2.DONE from being written."""
    import os
    old = SCV.part_fresh
    SCV.part_fresh = lambda *a, **k: True                        # signatures need the raw detector parts
    part, out = SCV.part_path("test", "IR", 1, "orig"), V.tbl("test", "candidates", 1)
    try:
        _fake_part("test", 1, n=2)
        assert not SCV.merged_fresh("test", 1)
        assert len(SCV.merge("test", 1)) == 2 and SCV.merged_fresh("test", 1)
        t0 = out.stat().st_mtime_ns
        os.utime(out, ns=(t0 - 5_000_000_000, t0 - 5_000_000_000))   # distinguishable from a rewrite "now"
        os.utime(part, ns=(t0 - 9_000_000_000, t0 - 9_000_000_000))
        t1 = out.stat().st_mtime_ns
        assert len(SCV.merge("test", 1)) == 2 and out.stat().st_mtime_ns == t1      # reused, not rewritten
        _fake_part("test", 1, n=3)                               # the part is rebuilt later than the table
        assert not SCV.merged_fresh("test", 1)
        assert any(str(out) in x for x in SCV.stale_outputs())
        assert len(SCV.merge("test", 1)) == 3 and out.stat().st_mtime_ns > t1 and SCV.merged_fresh("test", 1)
        assert not any(str(out) in x for x in SCV.stale_outputs())
        SCV.part_fresh = lambda *a, **k: False                   # a part that no longer matches its inputs
        assert any("stale part" in x for x in SCV.stale_outputs())
        e = raises(SystemExit, SCV.merge, "test", 1)
        assert "missing or older" in str(e)
    finally:
        SCV.part_fresh = old
        for f in (part, out):
            if f.exists():
                f.unlink()


def test_study_grid_and_decision():
    base = VC.default_params()
    grid = SCV.study_grid(base)
    assert VC.encode_params(grid[0]) == VC.encode_params(base)
    assert len({json.dumps(VC.encode_params(g), sort_keys=True) for g in grid}) == len(grid)
    assert any(math.isinf(g["trim_k"]) for g in grid)
    cc = V.cfg()["stage2"]["corner"]
    tab = {"mean": {"mean_r": 0.900}, "consensus": {"mean_r": 0.903}, "edge": {"mean_r": 0.905}}
    px = {"oof": {"iou": {"mean": 0.95, "consensus": 0.951, "edge": 0.952}, "iou_poly_vs_mean": {"p5": 0.97}},
          "test": {"iou": {"mean": 0.95, "consensus": 0.951, "edge": 0.953}, "iou_poly_vs_mean": {"p5": 0.965}}}
    d = SCV.decide_geometry(0.003, tab, px, cc, True)
    assert d["geom_allowed"] == ["mean", "consensus", "edge"] and d["geom_src"] == "edge" and not d["warnings"]
    assert SCV.decide_geometry(0.003, tab, px, cc, False)["geom_allowed"] == ["mean", "consensus"]
    assert SCV.decide_geometry(0.0001, tab, px, cc, True)["geom_allowed"] == ["mean"]         # (a) OOF gain too small
    bad = json.loads(json.dumps(px))
    bad["test"]["iou"]["consensus"] = 0.94                                                    # (b) test proxy worse
    d = SCV.decide_geometry(0.003, tab, bad, cc, True)
    assert d["geom_allowed"] == ["mean"] and d["geom_src"] == "mean"
    assert any("geom_direction_mismatch" in w for w in d["warnings"])
    bad = json.loads(json.dumps(px))
    bad["test"]["iou_poly_vs_mean"]["p5"] = 0.94                                              # (c) P5 drop > 0.02
    assert SCV.decide_geometry(0.003, tab, bad, cc, True)["geom_allowed"] == ["mean"]
    bad = json.loads(json.dumps(px))
    bad["test"]["iou"]["edge"] = 0.94                                                         # edge fails alone
    assert SCV.decide_geometry(0.003, tab, bad, cc, True)["geom_allowed"] == ["mean", "consensus"]
    d = SCV.decide_geometry(None, {}, {"oof": {}, "test": {}}, cc, True)                      # nothing measurable
    assert d["geom_allowed"] == ["mean"] and d["geom_src"] == "mean" and any("proxy_empty" in w for w in d["warnings"])


def test_sources_and_paths():
    assert SCV.raw_part_path("oof", 2, "obbg", 3, "agc") == V.OOF / "parts" / "det_raw_polys" / "IR_obbg_r2_f3_agc.parquet"
    assert SCV.raw_part_path("test", 1, "seg", 0) == V.TEST / "parts" / "det_raw_polys" / "IR_seg_r1_f0.parquet"
    assert SCV.expected_parts("oof", 1) == [("IR", "orig")]
    assert SCV.expected_parts("oof", 2) == [("EO", "orig"), ("IR", "orig"), ("IR", "agc")]
    assert SCV.expected_parts("test", 2) == [("EO", "orig"), ("IR", "orig")]
    exp = SCV.expected_sources("test", "IR", 1, "orig")
    assert len(exp) == 15 and SCV.available_sources("test", "IR", 1, "orig") == []
    e = raises(FileNotFoundError, SCV.require_sources, "test", "IR", 1, "orig")
    assert "15 of 15" in str(e)
    raises(ValueError, SCV.expected_sources, "test", "IR", 2, "agc")
    raises(ValueError, SCV.expected_sources, "oof", "IR", 1, "agc")
    raises(ValueError, SCV.expected_sources, "oof", "EO", 2, "agc")
    assert SCV.det_ckpt_dir(1, "obbg", 2) == V.CKPT / "det_ir_puregray_r1" / "obbg" / "fold2"
    assert SCV.det_ckpt_dir(1, "seg", 2) == V.CKPT / "det_ir_detrend_r1" / "seg" / "fold2"
    assert SCV.det_ckpt_dir(2, "obb", 0) == V.CKPT / "det_ir_selftrain_r2" / "obb" / "fold0"
    assert SCV._auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0 and SCV._auc([1, 1], [0.1, 0.2]) is None


if __name__ == "__main__":
    import sys
    import traceback
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception:
            failed += 1
            print(f"FAIL {n}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
