# -*- coding: utf-8 -*-
"""CPU unit tests of the v20 white-point selection (src/s6v20_core.py, src/s6v20_select.py): palette estimation and
round trip, idx exactness, simulator, module mask (ROI == full image, 5x5 erosion, 30-px rule), robust neighbour z
(both readings), pct with -inf, v20 ranking, replace / union labels and reason priority, adjacent-frame search and
vote on a synthetic homography, byte identity of the untouched submission entries. Synthetic data only.

    python tests/test_s6v20.py
"""
import _env

ROOT = _env.setup()

import v2common as V  # noqa: E402

import collections  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import s6v20_core as K  # noqa: E402
import s6v20_select as S  # noqa: E402

H_, W_ = 512, 640


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def ramp_palette(n=256) -> np.ndarray:
    """Inferno-like BGR ramp (dark purple -> red -> orange -> yellow -> white), strictly increasing luma."""
    t = np.linspace(0.0, 1.0, n)
    r = np.clip(40 + 215 * np.minimum(t / 0.55, 1.0), 0, 255)
    g = np.clip(255 * np.clip((t - 0.3) / 0.6, 0, 1), 0, 255)
    b = np.clip(110 * (1 - np.clip(t / 0.4, 0, 1)) + 245 * np.clip((t - 0.8) / 0.2, 0, 1), 0, 255)
    return np.stack([b, g, r], axis=1)


# ----------------------------------------------------------------------------- 2.1 / 3.1 / 3.2
def test_pseudo_criterion():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, (64, 80), dtype=np.uint8)
    gray3 = np.dstack([g, g, g])
    assert K.chroma(gray3) == 0.0 and not K.is_pseudo_image(gray3)
    col = gray3.copy()
    col[..., 0] = np.clip(col[..., 0].astype(int) + 3, 0, 255)
    assert K.is_pseudo_image(col)                         # mean(max - min) ~3 > 2.0
    col2 = gray3.copy()
    col2[:, :40, 2] = np.clip(col2[:, :40, 2].astype(int) + 3, 0, 255)
    assert not K.is_pseudo_image(col2)                    # ~1.5 < 2.0 (int16: no uint8 wrap-around)


def test_index_image_exact_and_round_trip():
    pal = ramp_palette()
    pal8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(1)
    lev = rng.integers(0, 256, (H_, W_))
    img = pal8[lev]
    img[:, :50] = 0                                       # background
    idx = K.index_image(img, pal8.astype(np.float64), 14)
    fg = img.max(axis=2) > 14
    assert (idx[~fg] == 0).all()
    assert (pal8[idx[fg]] == img[fg]).all()               # nearest entry has distance 0 (duplicates: first one)
    # brute force on random colours (ties -> first index)
    cols = rng.integers(0, 256, (2000, 1, 3), dtype=np.uint8)
    cols[:, 0, 0] = np.maximum(cols[:, 0, 0], 15)
    got = K.index_image(cols, pal, 14)[:, 0]
    d = ((cols[:, 0, None, :].astype(np.float64) - pal[None]) ** 2).sum(-1)
    assert (got == d.argmin(axis=1)).all()
    assert (K.white_image(img) == img.min(axis=2)).all()


def test_palette_from_samples():
    pal = ramp_palette()
    pal8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(2)
    samples = pal8[rng.integers(0, 256, 200000)]
    for binning in ("equal_count", "quantile_edges"):
        p = dict(K.cfg()["palette"], binning=binning)
        est, cols, pos = K.palette_from_samples(samples, p)
        assert est.shape == (256, 3) and cols.shape[1] == 3
        luma = est @ np.asarray(p["luma"])
        assert np.all(np.diff(luma) >= -1e-9), binning    # 0 = coldest ... 255 = hottest
        assert np.abs(est - pal).mean() < 3.0, (binning, np.abs(est - pal).mean())
    # sampling: n per image without replacement, only fg pixels
    img = np.zeros((40, 50, 3), np.uint8)
    img[5:25, 5:45] = (10, 200, 30)
    img[30:35, 5:10] = (14, 14, 14)                       # max == 14 is background
    s = K.sample_fg(img, np.random.default_rng(0), 100, 14)
    assert s.shape == (100, 3) and (s == (10, 200, 30)).all()
    s = K.sample_fg(img, np.random.default_rng(0), 10 ** 6, 14)
    assert len(s) == 20 * 40


def test_simulator():
    pal = ramp_palette()
    g = np.zeros((H_, W_), np.uint8)
    yy, xx = np.mgrid[0:H_, 0:W_]
    g[50:450, 60:600] = (40 + 0.25 * (xx[50:450, 60:600] - 60)).astype(np.uint8)
    sim = K.simulate_pseudo(g, pal, K.cfg()["sim"])
    assert sim.shape == (H_, W_, 3) and sim.dtype == np.uint8
    assert sim[:30, :30].max() <= 14                       # background stays black (after JPEG)
    fg = g > 14
    lo, hi = np.percentile(g[fg].astype(float), [1, 99])
    lev = np.clip(np.rint((g.astype(float) - lo) / (hi - lo) * 255), 0, 255)
    idx = K.index_image(sim, pal, 14).astype(float)
    inner = np.zeros_like(fg)
    inner[60:440, 80:580] = True
    assert np.abs(idx[inner] - lev[inner]).mean() < 3.0, np.abs(idx[inner] - lev[inner]).mean()


# ----------------------------------------------------------------------------- 3.3 mask
def test_mask_roi_equals_full_and_erosion():
    p = K.cfg()["mask"]
    rng = np.random.default_rng(3)
    shape = (120, 160)
    polys = [[[10, 10], [29, 10], [29, 29], [10, 29]], [[-5.6, 20.2], [30.4, 18.7], [33.1, 60.5], [-8.0, 58.9]],
             [[150.2, 100.1], [170.4, 101.0], [168.0, 130.2], [149.7, 127.3]], [[40.4, 40.6], [70.5, 80.5]],
             [[300, 300], [320, 300], [320, 320], [300, 320]]]
    for _ in range(60):
        c = rng.uniform([-20, -20], [180, 140])
        a, b = rng.uniform(3, 40, 2)
        th = rng.uniform(0, np.pi)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        polys.append((np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) @ R.T + c).tolist())
    for mode in ("round", "trunc"):
        pm = dict(p, vertex_round=mode)
        for q in polys:
            full = K.module_mask_full(q, shape, pm)
            r = K.module_roi_mask(q, shape, pm)
            got = np.zeros(shape, bool)
            if r is not None:
                y0, x0, m = r
                got[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
            assert (got == full).all(), (mode, q)
    m = K.module_mask_full([[10, 10], [29, 10], [29, 29], [10, 29]], shape, p)
    assert m.sum() == 16 * 16 and m[12, 12] and not m[11, 12]          # 20x20 filled, eroded by 2 px per side
    m2 = K.module_mask_full([[10, 10], [29, 29]], shape, p)              # 2-point box = rectangle
    assert (m2 == m).all()
    edge = K.module_mask_full([[0, 0], [19, 0], [19, 19], [0, 19]], shape, p)
    assert edge[0, 0] and edge.sum() == 18 * 18                          # the image border does not erode


def test_min_px_rule_and_features():
    pal = ramp_palette()
    pal8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    img = np.zeros((H_, W_, 3), np.uint8)
    polys = []
    for r in range(3):
        for c in range(4):
            x0, y0 = 20 + c * 60, 20 + r * 90
            img[y0:y0 + 80, x0:x0 + 50] = pal8[60]
            polys.append([[x0, y0], [x0 + 49, y0], [x0 + 49, y0 + 79], [x0, y0 + 79]])
    img[60:66, 40:46] = (255, 255, 255)                   # white spot in module 0 (36 px > 0.5 % of 46 x 76)
    polys.append([[400, 400], [409, 400], [409, 409], [400, 409]])   # 10x10 -> 6x6 = 36 px: scored
    polys.append([[450, 400], [457, 400], [457, 407], [450, 407]])   # 8x8 -> 4x4 = 16 px: unscored
    img[400:410, 400:410] = pal8[60]
    img[400:408, 450:458] = pal8[60]
    f = K.image_features(img, polys, pal8.astype(float))
    assert f["n_px"][12] == 36 and np.isfinite(f["peak"][12])
    assert f["n_px"][13] == 16 and np.isnan(f["peak"][13]) and np.isnan(f["wpeak"][13])
    assert f["wpeak"][0] > 100 and f["peak"][0] > 100 and np.nanmax(f["wpeak"][1:12]) == 0
    z = f["wpeak_k_scored_first"]
    assert z[0] > 50 and np.isnan(z[13]) and np.nanmax(np.abs(z[1:12])) < 1e-9
    assert abs(f["cx"][0] - (20 + 49 / 2)) < 1e-9


# ----------------------------------------------------------------------------- 3.4 robust z
def test_neighbour_z_both_readings():
    p = K.cfg()["neighbours"]
    cent = np.stack([np.arange(10.0), np.zeros(10)], axis=1)
    vals = np.zeros(10)
    vals[0] = 10.0
    z = K.neighbour_z(cent, vals, "scored_first", p)
    assert z[0] == 10.0 and z[5] == 0.0 and z[4] == 0.0              # MAD 0 -> scale floor 1.0
    p3 = dict(p, k=3)
    cent = np.stack([np.arange(6.0), np.zeros(6)], axis=1)
    vals = np.array([5.0, np.nan, np.nan, 1.0, 2.0, 3.0])
    za = K.neighbour_z(cent, vals, "scored_first", p3)
    zb = K.neighbour_z(cent, vals, "knn_then_drop", p3)
    assert abs(za[0] - (5 - 2) / 1.4826) < 1e-12                       # nb [1, 2, 3]: median 2, MAD 1
    assert np.isnan(zb[0])                                             # nearest 3 = {1, 2, 3} -> 1 valid < 3
    assert np.isnan(za[1]) and np.isnan(zb[2])                         # unscored modules stay unscored
    assert np.isnan(K.neighbour_z(cent[:3], np.array([1.0, 2.0, 3.0]), "scored_first", p)).all()  # 2 neighbours
    raises(ValueError, K.neighbour_z, cent, vals, "bogus", p)


# ----------------------------------------------------------------------------- 4 ranking
def test_pct_and_rank():
    x = np.array([3.0, np.nan, 1.0, 2.0])
    assert np.allclose(K.pct(x), [0.75, 0.0, 0.25, 0.5])
    assert np.allclose(K.pct(np.array([3.0, -np.inf, 1.0, 2.0]), "stable"), [0.75, 0.0, 0.25, 0.5])
    assert len(K.pct(np.array([]))) == 0
    peak = np.array([9, 1, 2, 3, 4, 5, np.nan], float)
    wpeak = np.array([0, 9, 1, 2, 3, 4, 5], float)
    wk = np.array([0, 9, 1, 2, 3, 4, np.nan], float)
    r = K.v20_rank(peak, wpeak, wk)
    assert np.allclose(r["A"], K.pct(peak))
    assert np.allclose(r["M"], (K.pct(wpeak) + K.pct(wk)) / 2)
    assert np.allclose(r["score"], np.maximum(r["A"], r["W"]))
    sel = K.top_n(r["score"], 2)
    assert sel[0] and sel[1] and sel.sum() == 2                        # best peak (A) + best white point (W)


def test_relabel():
    lab = ["hotspot", "hotspot", "solar_panel", "solar_panel"]
    s = [True, False, True, False]
    assert K.relabel(lab, s, "replace") == ["hotspot", "solar_panel", "hotspot", "solar_panel"]
    assert K.relabel(lab, s, "union") == ["hotspot", "hotspot", "hotspot", "solar_panel"]
    raises(ValueError, K.relabel, lab, s, "bogus")


# ----------------------------------------------------------------------------- 4.2 temporal
def textured(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((H_, W_), 30, np.uint8)
    for _ in range(400):
        x, y = rng.integers(0, W_ - 20), rng.integers(0, H_ - 20)
        w, h = rng.integers(5, 40, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), int(rng.integers(40, 255)), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_adjacency_on_synthetic_homography():
    Ht = np.array([[np.cos(0.04), -np.sin(0.04), 25.0], [np.sin(0.04), np.cos(0.04), -12.0], [0.0, 0.0, 1.0]])
    a = textured(4)
    b = cv2.warpPerspective(a, Ht, (W_, H_))
    c_ = textured(5)
    tmp = Path(tempfile.mkdtemp(dir=ROOT))
    paths = {}
    for k, im in (("A", a), ("B", b), ("C", c_)):
        paths[k] = str(tmp / f"{k}.png")
        cv2.imwrite(paths[k], cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    adj = K.build_adjacency(["A", "B", "C"], 1, K.cfg()["temporal"], paths=paths)
    assert adj["pairs"] == [["A", "B"]] and adj["n_images_with_adjacent"] == 2, adj["pairs"]
    e = [x for x in adj["edges"] if x["a"] == "A" and x["b"] == "B"][0]
    assert e["ok"] and e["n_inliers"] >= 40
    pts = np.array([[100.0, 100.0], [500.0, 120.0], [320.0, 400.0]])
    est = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.array(e["H"])).reshape(-1, 2)
    tru = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Ht).reshape(-1, 2)
    assert np.abs(est - tru).max() < 2.0, np.abs(est - tru).max()
    af = K.adjacent_frames(adj)
    assert [k for k, _ in af["A"]] == ["B"] and [k for k, _ in af["B"]] == ["A"] and "C" not in af
    rest = K.restrict_adjacency(adj, ["A", "C"])
    assert rest["n_pairs"] == 0 and rest["search_all"]["n_pairs"] == 1


def test_temporal_vote():
    Ht = np.array([[np.cos(0.05), -np.sin(0.05), 30.0], [np.sin(0.05), np.cos(0.05), 8.0], [0.0, 0.0, 1.0]])
    boxes_a = [[[x, y], [x + 40, y], [x + 40, y + 60], [x, y + 60]] for y in (50, 130) for x in (50, 100, 150)]
    boxes_b = [K.transform_pts(q, Ht).tolist() for q in boxes_a]
    boxes_b[4] = (np.asarray(boxes_b[4]) + [25.0, 0.0]).tolist()          # IoU < 0.5: no vote for A's box 4
    polys = {"A": boxes_a, "B": boxes_b, "C": boxes_a}
    labels = {"A": ["solar_panel"] * 6, "B": ["hotspot", "hotspot", "solar_panel", "solar_panel", "hotspot",
                                              "solar_panel"], "C": ["hotspot"] + ["solar_panel"] * 5}
    adjf = {"A": [("B", Ht), ("C", np.eye(3))], "B": [("A", np.linalg.inv(Ht))], "C": [("A", np.eye(3))]}
    v = K.temporal_votes(polys, labels, adjf, 0.5)
    assert v[("A", 0)]["hot"] == 2 and v[("A", 0)]["panel"] == 0
    assert (v[("A", 1)]["hot"], v[("A", 1)]["panel"]) == (1, 1) and v[("A", 1)]["hot_refs"][0][:2] == ("B", 1)
    assert v[("A", 1)]["hot_refs"][0][2] > 0.99                            # exact transform: IoU ~ 1
    assert (v[("A", 4)]["hot"], v[("A", 4)]["panel"]) == (0, 1)            # B's box 4 shifted: only C votes
    adds = K.temporal_adds(polys, labels, adjf, 0.5)
    assert set(adds) == {("A", 0)}, set(adds)                              # A1: 1 hot vs 1 panel is not "more"


# ----------------------------------------------------------------------------- select: labels, reasons, bytes
def synthetic_base():
    q = lambda x, y: [[float(x), float(y)], [x + 40.0, float(y)], [x + 40.0, y + 60.0], [float(x), y + 60.0]]  # noqa
    sub = collections.OrderedDict()
    sub["test/EO/image/test_001.jpg"] = [{"label": "solar_panel", "points": q(10, 10)},
                                         {"label": "crack", "points": q(60, 10), "reason": "裂"}]
    sub["test/IR/image/test_001.jpg"] = [{"label": "hotspot", "points": q(10, 10), "reason": "R1"},
                                         {"label": "hotspot", "points": q(60, 10), "reason": "R1"},
                                         {"label": "solar_panel", "points": q(110, 10)},
                                         {"label": "solar_panel", "points": q(160, 10)}]
    sub["test/IR/image/test_002.jpg"] = [{"label": "hotspot", "points": q(10, 10), "reason": "G"}]   # gray IR
    sub["test/IR/image/test_003.jpg"] = [{"label": "solar_panel", "points": q(10, 10)},
                                         {"label": "solar_panel", "points": q(60, 10)}]
    sub["test/IR/image/test_004.jpg"] = [{"label": "hotspot", "points": q(10, 10), "reason": "R2"},
                                         {"label": "solar_panel", "points": q(60, 10)}]
    sub["test/IR/image/test_005.jpg"] = [{"label": "solar_panel", "points": q(10, 10)},
                                         {"label": "solar_panel", "points": q(60, 10)}]
    keys = ["test/IR/image/test_001.jpg", "test/IR/image/test_003.jpg", "test/IR/image/test_004.jpg",
            "test/IR/image/test_005.jpg"]
    sel = {(k, i): False for k in keys for i in range(len(sub[k]))}
    for ki in (("test/IR/image/test_001.jpg", 0), ("test/IR/image/test_001.jpg", 2),
               ("test/IR/image/test_003.jpg", 1), ("test/IR/image/test_004.jpg", 1),
               ("test/IR/image/test_005.jpg", 0)):
        sel[ki] = True
    return sub, keys, sel


def test_apply_replace_union_reasons_and_temporal():
    sub, keys, sel = synthetic_base()
    raw = K.dumps_compact(sub)
    base = json.loads(raw.decode("utf-8"))
    h2 = json.loads(raw.decode("utf-8"))
    h2["test/IR/image/test_001.jpg"][2] = {"label": "hotspot", "points": h2["test/IR/image/test_001.jpg"][2]["points"],
                                           "reason": "H2R"}
    h2["test/IR/image/test_003.jpg"][1]["points"][0][0] += 0.5             # not identical, IoU >= 0.9, but a panel
    h2map = S.h2_reason_map(base, h2, keys, 0.9)
    assert h2map[("test/IR/image/test_001.jpg", 2)] == ("H2R", "identical")
    assert h2map[("test/IR/image/test_003.jpg", 1)] == (None, "iou")
    # test_005 <-> test_003 are adjacent frames (identity homography, same layout)
    adjf = {"test/IR/image/test_003.jpg": [("test/IR/image/test_005.jpg", np.eye(3))],
            "test/IR/image/test_005.jpg": [("test/IR/image/test_003.jpg", np.eye(3))]}
    new, st = S.apply_v20(base, keys, sel, "replace", adjf, h2map, "FIX", 0.5)
    t1 = new["test/IR/image/test_001.jpg"]
    assert [o["label"] for o in t1] == ["hotspot", "solar_panel", "hotspot", "solar_panel"]
    assert t1[0]["reason"] == "R1" and "reason" not in t1[1] and t1[2]["reason"] == "H2R"
    t3, t4, t5 = (new[f"test/IR/image/test_00{i}.jpg"] for i in (3, 4, 5))
    assert t3[1] == {"label": "hotspot", "points": base["test/IR/image/test_003.jpg"][1]["points"], "reason": "FIX"}
    assert [o["label"] for o in t4] == ["solar_panel", "hotspot"] and t4[1]["reason"] == "R2"   # image majority
    assert t5[0]["reason"] == "FIX"
    # 4.2: test_003 obj 0 <- test_005 obj 0 (hot), test_005 obj 1 <- test_003 obj 1 (hot): both added
    assert t3[0] == {"label": "hotspot", "points": base["test/IR/image/test_003.jpg"][0]["points"], "reason": "FIX"}
    assert t5[1]["label"] == "hotspot" and st["n_temporal_adds"] == 2
    assert st["reason_src"] == {"kept_base": 1, "h2": 1, "fixed": 2, "image_majority": 1, "temporal_adjacent": 2}
    assert st["flow"]["hot_to_panel"] == 2 and st["pseudo_hotspots"] == 7
    assert new["test/IR/image/test_002.jpg"] is base["test/IR/image/test_002.jpg"]
    S.verify(new, base, keys)
    nu, su = S.apply_v20(base, keys, sel, "union", {}, h2map, "FIX", 0.5)
    assert [o["label"] for o in nu["test/IR/image/test_001.jpg"]] == ["hotspot", "hotspot", "hotspot", "solar_panel"]
    assert nu["test/IR/image/test_001.jpg"][1]["reason"] == "R1" and su["flow"]["hot_kept_union"] == 2
    S.verify(nu, base, keys)
    bad = json.loads(K.dumps_compact(new).decode("utf-8"))
    bad["test/IR/image/test_001.jpg"][3]["points"][0][0] += 1.0
    raises(RuntimeError, S.verify, bad, base, keys)


def test_byte_identity_of_untouched_entries():
    sub, keys, sel = synthetic_base()
    raw = K.dumps_compact(sub)
    base = json.loads(raw.decode("utf-8"))
    new, _ = S.apply_v20(base, keys, sel, "replace", {}, {}, "推測可能因內部隱裂", 0.5)
    tmp = Path(tempfile.mkdtemp(dir=ROOT))
    p = tmp / "new.json"
    p.write_bytes(K.dumps_compact(new))
    r = S.verify_bytes(p, raw, keys)
    assert r["untouched_entries_byte_identical"] == 2 and r["pseudo_entries"] == 4
    assert r["pseudo_entries_changed"] == 4
    # a re-formatted float in an untouched entry is detected on the file bytes
    txt = p.read_bytes().replace(b'"test/IR/image/test_002.jpg":[{"label":"hotspot","points":[[10.0,',
                                 b'"test/IR/image/test_002.jpg":[{"label":"hotspot","points":[[10.00,')
    assert txt != p.read_bytes()
    p.write_bytes(txt)
    raises(RuntimeError, S.verify_bytes, p, raw, keys)
    p.write_bytes(json.dumps(new, ensure_ascii=False, indent=1).encode("utf-8"))   # not compact
    raises(RuntimeError, S.verify_bytes, p, raw, keys)


def test_overlap_and_sums():
    q = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
    q2 = [[2.0, 0.0], [12.0, 0.0], [12.0, 10.0], [2.0, 10.0]]             # IoU 8/12 = 0.67
    q3 = [[50.0, 50.0], [60.0, 50.0], [60.0, 60.0], [50.0, 60.0]]
    o = S.overlap({"k": [q, q3]}, {"k": [q2], "z": [q]})
    assert o == {"ours": 2, "ref": 1, "ours_matched": 1, "ref_matched": 1}
    assert S.majority_sentence([{"label": "hotspot", "reason": "a"}, {"label": "hotspot", "reason": "b"},
                                {"label": "hotspot", "reason": "b"}, {"label": "solar_panel"}]) == "b"
    assert S.majority_sentence([{"label": "solar_panel", "points": q}]) is None


# ----------------------------------------------------------------------------- regressions (integrator review)
DOC_SENTENCE = "推測係電池片內部微裂或接觸電阻上升，於運轉時形成異常溫升。"


def test_reason_rule_default_is_doc_4_1():
    """Default reasons of NEW hotspots = doc 4.1 literally: the image's most common base hotspot sentence, else the
    doc's fixed sentence; H2's module sentences only with the opt-in reasons.mode h2_priority."""
    c = K.cfg()
    assert c["reasons"]["mode"] == "doc" and c["reasons"]["fixed_key"] == "doc"
    assert c["reasons"]["sentences"]["doc"] == DOC_SENTENCE
    sub, keys, sel = synthetic_base()
    raw = K.dumps_compact(sub)
    base = json.loads(raw.decode("utf-8"))
    h2 = json.loads(raw.decode("utf-8"))
    for k, j, r in (("test/IR/image/test_001.jpg", 2, "H2R"), ("test/IR/image/test_005.jpg", 0, "H2R5")):
        h2[k][j] = {"label": "hotspot", "points": h2[k][j]["points"], "reason": r}   # module-specific H2 sentences
    h2map, fixed, mode = S.reason_sources(c, base, keys, h2)
    assert h2map == {} and fixed == DOC_SENTENCE and mode == "doc"
    new, st = S.apply_v20(base, keys, sel, "replace", {}, h2map, fixed, 0.5)
    assert new["test/IR/image/test_001.jpg"][2]["reason"] == "R1"                 # image majority, not H2's
    assert new["test/IR/image/test_004.jpg"][1]["reason"] == "R2"                 # majority incl. the demoted one
    assert new["test/IR/image/test_003.jpg"][1]["reason"] == DOC_SENTENCE         # no base hotspot in the image
    assert new["test/IR/image/test_005.jpg"][0]["reason"] == DOC_SENTENCE
    assert st["reason_src"] == {"kept_base": 1, "image_majority": 2, "fixed": 2}
    h2m2, fx2, md2 = S.reason_sources(c, base, keys, h2, "h2_priority", "h2_f1text")   # opt-in, not the doc
    assert md2 == "h2_priority" and fx2 == c["reasons"]["sentences"]["h2_f1text"]
    new2, st2 = S.apply_v20(base, keys, sel, "replace", {}, h2m2, fx2, 0.5)
    assert new2["test/IR/image/test_001.jpg"][2]["reason"] == "H2R"
    assert new2["test/IR/image/test_005.jpg"][0]["reason"] == "H2R5"
    assert new2["test/IR/image/test_003.jpg"][1]["reason"] == fx2 and st2["reason_src"]["h2"] == 2
    raises(ValueError, S.reason_sources, c, base, keys, h2, "bogus")
    raises(KeyError, S.reason_sources, c, base, keys, h2, "doc", "nope")


def test_adjacent_frames_own_vs_sym():
    """sym (the 4.2 vote) adds the inverse of a pair verified one way only; own (the doc-8.5 consistency statistic)
    keeps each image's own verified edges only."""
    Hab = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0], [0.0, 0.0, 1.0]])
    adj = {"edges": [{"a": "A", "b": "B", "ok": True, "H": Hab.tolist()},
                     {"a": "B", "b": "A", "ok": False, "H": None},
                     {"a": "C", "b": "A", "ok": True, "H": np.eye(3).tolist()},
                     {"a": "A", "b": "C", "ok": True, "H": (2.0 * np.eye(3)).tolist()}]}
    sym, own = K.adjacent_frames(adj), K.adjacent_frames(adj, "own")
    assert [k for k, _ in sym["A"]] == ["B", "C"] and [k for k, _ in sym["B"]] == ["A"]
    assert np.allclose(sym["B"][0][1], np.linalg.inv(Hab)) and np.allclose(sym["A"][1][1], 2.0 * np.eye(3))
    assert [k for k, _ in own["A"]] == ["B", "C"] and [k for k, _ in own["C"]] == ["A"] and "B" not in own
    raises(ValueError, K.adjacent_frames, adj, "bogus")
    # consistency on the two adjacencies: B's box is a counterpart of A's box only through the inverse edge
    import s6v20_validate as VAL
    box = [[10.0, 10.0], [50.0, 10.0], [50.0, 70.0], [10.0, 70.0]]
    polys = {"A": [box], "B": [K.transform_pts(box, Hab).tolist()], "C": [box]}
    row = {("A", 0): 0, ("B", 0): 1, ("C", 0): 2}
    sel = np.array([False, True, False])
    cs = VAL.consistency(sel, K.correspondences(polys, sym, 0.5), row)
    co = VAL.consistency(sel, K.correspondences(polys, own, 0.5), row)
    assert cs["pairs"] == 1 and cs["pair_rate"] == 0.0 and co["pairs"] == 0 and co["pair_rate"] is None


def test_vertex_rounding_only_matters_for_float_vertices():
    """The official test boxes have integer vertices (round == trunc), cliff_safe / the train GT float ones (the
    rounding changes the mask): hence (d) runs on both box sets and (a) decides the reading."""
    p = K.cfg()["mask"]
    assert p["vertex_round"] == "round"
    shape = (100, 120)
    q_int = [[10, 10], [60, 12], [58, 50], [9, 48]]
    q_flt = [[10.6, 10.7], [60.8, 12.5], [58.9, 50.6], [9.7, 48.8]]
    mi = [K.module_mask_full(q_int, shape, dict(p, vertex_round=m)) for m in ("round", "trunc")]
    mf = [K.module_mask_full(q_flt, shape, dict(p, vertex_round=m)) for m in ("round", "trunc")]
    assert (mi[0] == mi[1]).all() and (mf[0] != mf[1]).any()
    import s6v20_validate as VAL
    v = VAL.sens_variants(K.cfg())
    assert set(v) == {"vertex_round=trunc", "palette.binning=quantile_edges", "palette.sampling=per_image_rng",
                      "argsort_kind=stable"}
    assert v["vertex_round=trunc"] == {"mask": {"vertex_round": "trunc"}}


def test_doc_population_and_sim_dev():
    """The doc-8.4 population = the modules with a wpeak_k (20,942 of 21,005); sim_dev is 0 on the doc's numbers."""
    import pandas as pd
    import s6v20_validate as VAL
    df = pd.DataFrame({"key": list("abcd"), "wpeak_k_scored_first": [1.0, np.nan, -2.0, np.inf * 0]})
    dp = VAL.doc_population(df, "scored_first")
    assert list(dp["key"]) == ["a", "c"] and list(dp.index) == [0, 1]
    d = VAL.DOC["sim"]
    blk = {"peak": {"overall_auc": d["peak_auc"]["overall"], "group_auc": {g: d["peak_auc"][g] for g in
                                                                           ("G01", "G02", "G03", "G04")},
                    "mean_ap": d["combo"]["peak"]["mean_ap"], "worst_auc": d["combo"]["peak"]["worst_auc"],
                    "top1.5": 0.3},
           "gpeak": {"overall_auc": d["gpeak_auc_overall"]}}
    for col in ("wpeak", "mean_w"):
        dc = d["combo"][col]
        blk[col] = {"mean_ap": dc["mean_ap"], "worst_auc": dc["worst_auc"], "top1.5": dc["top1.5"],
                    "curve": {"precision": list(d["curve_prec"]), "recall": list(d["curve_rec"])}}
    r = VAL.sim_dev(blk)
    assert r["total"] < 1e-12 and len(r["devs"]) == 6 + 8 + 2 * 7
    blk["gpeak"]["overall_auc"] -= 0.004
    assert abs(VAL.sim_dev(blk)["total"] - 0.004) < 1e-12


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
