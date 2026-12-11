# -*- coding: utf-8 -*-
"""Synthetic tests of src/thermal_v2.py (CPU only, a few seconds; run on biglaptop):

    python tests/test_thermal_v2.py          # or: python -m pytest -q tests/test_thermal_v2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import thermal_v2 as TV  # noqa: E402


# ----------------------------------------------------------------------------- synthetic scenes
def rot_rect(cx, cy, w, h, deg):
    """Corners (4,2) of a w x h rectangle centred at (cx, cy) rotated by deg (w = first edge)."""
    a = np.deg2rad(deg)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    c = np.array([cx, cy])
    return np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2,
                     c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2])


def fill(img, quad, val):
    ip = np.rint((np.asarray(quad) - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(img, [ip], float(val), cv2.LINE_8, 4)


def grid(rows=3, cols=4, mw=140, mh=84, gap=10, x0=20, y0=20):
    return [np.array([[x, y], [x + mw, y], [x + mw, y + mh], [x, y + mh]], float)
            for r in range(rows) for c in range(cols)
            for x, y in [(x0 + c * (mw + gap), y0 + r * (mh + gap))]]


def render(quads, base=100.0, noise=1.0, seed=0, H=512, W=640, extra=()):
    """quads at `base` + Gaussian noise; extra = [(quad, value)] painted on top. -> (uint8 gray, bool mask)."""
    img = np.zeros((H, W), np.float32)
    for q in quads:
        fill(img, q, base)
    mask = img > 0
    for q, val in extra:
        fill(img, q, val)
    img = img + np.random.default_rng(seed).normal(0, noise, img.shape).astype(np.float32) * mask
    out = np.clip(np.rint(img), 15, 255).astype(np.uint8)
    out[~mask] = 0
    return out, mask


def strip_of(q, frac=1 / 3):
    """Sub-quad covering the first `frac` of the short side of an axis-aligned module, full long side."""
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    return np.array([[x0, y0], [x1, y0], [x1, y0 + frac * (y1 - y0)], [x0, y0 + frac * (y1 - y0)]])


# ----------------------------------------------------------------------------- tests
def test_inset_rule():
    assert TV.inset_for(50) == 2 and TV.inset_for(40) == 2 and TV.inset_for(20) == 1 and TV.inset_for(8) == 0
    q = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], float)          # short 8 -> no inset, 80 px
    g, m = render([q], H=32, W=32)
    df = TV.ir_module_features(g, [q], m)
    assert df.inset_px[0] == 0 and df.diag_n_px[0] == 80, df.diag_n_px[0]
    q2 = np.array([[2, 2], [62, 2], [62, 52], [2, 52]], float)      # short 50 -> 2 px inset: 56 x 46
    g, m = render([q2], H=64, W=64)
    df = TV.ir_module_features(g, [q2], m)
    assert df.inset_px[0] == 2 and df.diag_n_px[0] == 56 * 46, df.diag_n_px[0]


def test_strip_along_long_side():
    quads = grid()
    hot = 5
    g, m = render(quads, extra=[(strip_of(quads[hot]), 160.0)])
    df = TV.ir_module_features(g, quads, m)
    r = df.iloc[hot]
    print("strip:", r[["v2_dself", "v2_zknn", "v2_zglob", "geo_hot_area_frac", "geo_axis_ratio",
                       "geo_through_long", "geo_through_short", "geo_n_blobs"]].round(3).to_dict())
    assert r.low_res_flag == 0
    assert r.geo_through_long > 0.9, r.geo_through_long
    assert r.geo_axis_ratio < 0.4, r.geo_axis_ratio
    assert 0.2 < r.geo_through_short < 0.5, r.geo_through_short
    assert 0.2 < r.geo_hot_area_frac < 0.45, r.geo_hot_area_frac
    assert r.geo_n_blobs == 1
    assert r.v2_dself > 40 and r.v2_zknn > 5 and r.v2_zglob > 5 and r.v2_zknn_dself > 5
    others = df.drop(index=hot)
    assert others.geo_hot_area_frac.max() < 0.02 and others.v2_zknn.abs().max() < 3
    # the strip covers 2.8 % of the in-mask pixels: the spec's image-P99 reference cuts inside it
    spec = TV.ir_module_features(g, quads, m, params={"hot_ref": "img_p99"}).iloc[hot]
    print("strip with hot_ref=img_p99: area", round(spec.geo_hot_area_frac, 3), "through", round(spec.geo_through_long, 3))
    assert spec.geo_hot_area_frac < 0.8 * r.geo_hot_area_frac


def test_rotated_strip():
    quads = [rot_rect(110 + 200 * (i % 3), 110 + 200 * (i // 3), 150, 90, 25.0) for i in range(6)]
    q = quads[4]
    u = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
    v = (q[3] - q[0]) / np.linalg.norm(q[3] - q[0])
    strip = np.array([q[0], q[1], q[1] + v * 30, q[0] + v * 30])     # 1/3 of the short side, full long side
    assert np.isclose(abs(u @ v), 0)
    g, m = render(quads, extra=[(strip, 170.0)])
    r = TV.ir_module_features(g, quads, m).iloc[4]
    print("rotated strip:", r[["geo_axis_ratio", "geo_through_long", "geo_through_short"]].round(3).to_dict())
    assert r.geo_through_long > 0.85 and r.geo_axis_ratio < 0.45 and r.geo_through_short < 0.5


def test_point_hotspot():
    quads = grid()
    hot = 6
    g, m = render(quads)
    x0, y0 = quads[hot].min(0)
    cv2.circle(g, (int(x0 + 70), int(y0 + 42)), 4, 200, -1)
    df = TV.ir_module_features(g, quads, m)
    r = df.iloc[hot]
    print("point:", r[["v2_dself", "v2_zknn", "geo_axis_ratio", "geo_through_long", "geo_n_blobs"]].round(3).to_dict())
    assert r.geo_through_long < 0.15, r.geo_through_long
    assert r.geo_axis_ratio > 0.7 and r.geo_n_blobs == 1
    assert r.v2_dself > 50 and r.v2_zknn > 5
    assert int(np.argmax(TV.v2_score(df, ecdf=TV.build_ecdf(df)))) == hot


def test_uniform_field_mad_floor():
    quads = grid()
    g, m = render(quads, noise=0.6, seed=3)
    df = TV.ir_module_features(g, quads, m)
    zc = ["v2_zknn", "v2_zknn_dself", "v2_zglob", "v2_zglob_dself"]
    print("uniform: max|z| v2", df[zc].abs().max().round(3).to_dict(), " v1", round(df.v1_zglob.abs().max(), 3))
    assert df[zc].abs().to_numpy().max() < 1.0
    assert df.geo_hot_area_frac.max() < 0.05


def test_tiny_module_low_res():
    quads = [np.array([[x, y], [x + 30, y], [x + 30, y + 18], [x, y + 18]], float)
             for x in range(10, 300, 40) for y in range(10, 120, 25)]
    hot = 7
    g, m = render(quads, extra=[(strip_of(quads[hot]), 190.0)])
    df = TV.ir_module_features(g, quads, m)
    r = df.iloc[hot]
    assert (df.low_res_flag == 1).all() and (df.inset_px == 1).all()
    for c in TV.SHAPE_COLS:
        assert (df[c] == 0).all(), c
    assert r.geo_hot_area_frac > 0.1 and r.diag_raw_geo_through_long > 0.5     # area kept; raw shape still stored
    assert int(np.argmax(df.v2_zknn.to_numpy())) == hot


def test_order_invariance_and_empty():
    quads = grid()
    g, m = render(quads, extra=[(strip_of(quads[2]), 150.0)], noise=2.0)
    a = TV.ir_module_features(g, quads, m)
    b = TV.ir_module_features(g, quads[::-1], m).iloc[::-1].reset_index(drop=True)
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)
    e = TV.ir_module_features(g, [], m)
    assert len(e) == 0 and list(e.columns) == TV.IR_COLUMNS
    assert set(TV.FEATURE_COLS_IR) <= set(a.columns)
    assert not any(c.startswith(("diag_", "v1_")) for c in TV.FEATURE_COLS_IR + TV.FEATURE_COLS_EO)
    assert len(TV.ir_module_features(g, [np.array([[5, 5], [5.2, 5.1], [5.1, 5.3]])], m)) == 1   # degenerate polygon


def test_eo_relative():
    quads = grid()
    rgb = np.zeros((512, 640, 3), np.uint8)
    for i, q in enumerate(quads):
        val = 180 if i == 3 else 100
        x0, y0 = q.min(0).astype(int)
        x1, y1 = q.max(0).astype(int)
        rgb[y0:y1, x0:x1] = val
        if i == 8:
            rgb[y0 + 10:y0 + 30, x0 + 10:x0 + 50] = 255                # specular highlight
    df = TV.eo_module_features(rgb, quads)
    assert df.eo_rel_L[3] > 20 and abs(df.eo_rel_L[0]) < 1e-3 and df.eo_rel_L_z[3] > 20
    assert df.eo_highlight_frac[8] > 0.05 and df.eo_highlight_frac[0] == 0 and df.eo_rel_contrast[8] > 5
    assert list(df.columns) == TV.EO_COLUMNS


if __name__ == "__main__":
    import time
    t0 = time.time()
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"all {len(tests)} tests passed in {time.time() - t0:.1f}s")
