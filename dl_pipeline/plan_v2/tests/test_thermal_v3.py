# -*- coding: utf-8 -*-
"""CPU unit tests of src/thermal_v3.py (SCHEMAS_V2.md section 5.4, WP-B): saturated junction dots (v2 blind, v3
not), warm module vs hotspot, degenerate 2-module image, order invariance, white core, gain invariance, ECDF
reference selection and the fallback max. Synthetic 640x512 images of a 6x8 module grid only (no dataset).

    python tests/test_thermal_v3.py      # or: python -m pytest -q tests/test_thermal_v3.py
"""
import _env

ROOT = _env.setup()

import v2common as V  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import thermal_v2 as TV  # noqa: E402
import thermal_v3 as T3  # noqa: E402

C = V.C
W, H = 640, 512
NC, NR = 6, 8
CW, CH, MW, MH = 106, 64, 98, 56
ZK = ["v3_zknn_d99", "v3_zknn_d95", "v3_zknn_d90", "v3_zknn_d80", "v3_zknn_hot"]


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def grid(nr=NR, nc=NC):
    quads, boxes = [], []
    mask = np.zeros((H, W), bool)
    for r in range(nr):
        for c in range(nc):
            x0, y0 = 6 + c * CW, 4 + r * CH
            x1, y1 = x0 + MW, y0 + MH
            mask[y0:y1, x0:x1] = True
            boxes.append((x0, y0, x1, y1))
            quads.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64))
    return quads, mask, boxes


def to_gray(f, mask):
    g = np.zeros(mask.shape, np.uint8)
    g[mask] = np.clip(np.rint(f[mask]), 16, 255).astype(np.uint8)
    return g


def saturated_scene(seed=1, hot_idx=3 * NC + 2):
    """Every module carries a 6x6 junction dot at 253 (0.66 % of its pixels: the v2 top-0.5 % peak is 253
    everywhere); module `hot_idx` also has a saturated blob over 30 % of its area."""
    quads, mask, boxes = grid()
    rng = np.random.default_rng(seed)
    f = 180.0 + rng.normal(0, 2.0, (H, W))
    for (x0, y0, x1, y1) in boxes:
        f[y0 + 8:y0 + 14, x0 + 46:x0 + 52] = 253.0
    x0, y0, x1, y1 = boxes[hot_idx]
    f[y0 + 16:y0 + 50, x0 + 10:x0 + 58] = 253.0           # 34 x 48 px = 30 % of 98 x 56
    return to_gray(f, mask), mask, quads, boxes, hot_idx


# ----------------------------------------------------------------------------- schema
def test_columns_and_constants():
    assert len(T3.FEATURE_COLS_V3) == 16 and len(set(T3.FEATURE_COLS_V3)) == 16
    assert T3.FEATURE_COLS_V3[:4] == ["v3_d99_n", "v3_d95_n", "v3_d90_n", "v3_d80_n"]
    assert T3.FEATURE_COLS_V3[-4:] == ["g3_axis_ratio", "g3_through_long", "g3_through_short", "g3_n_blobs_norm"]
    assert T3.AUX_COLS_V3 == ["v3_n_px", "v3_p50", "v3_d99", "v3_d95", "v3_d90", "v3_d80", "v3_hot_frac",
                              "v3_white_frac", "v3_n_nb", "v3_scale", "v3_thr", "v3_zmax"]
    assert T3.LEGACY_COLS == ["v2_zknn", "v2_dself", "v2_dself_n", "v2_zglob", "v2_sat_frac", "geo_hot_area_frac",
                              "low_res_flag"]
    assert not set(T3.FEATURE_COLS_V3) & set(T3.AUX_COLS_V3) and T3.SLOG_COLS_V3 <= set(T3.FEATURE_COLS_V3)
    assert {"v3_zknn_d99", "v3_zglob_d90", "v3_d80_n"} <= T3.SLOG_COLS_V3
    assert len(T3.score_cols()) == 3 and set(T3.score_cols()) | set(T3.level_cols()) | {"v2_dself", "v2_zknn"} \
        == set(T3.ecdf_cols())
    g, mask, quads, _, _ = saturated_scene()
    df = T3.ir_module_features_v3(g, quads, mask)
    assert list(df.columns) == T3.FEATURE_COLS_V3 + T3.AUX_COLS_V3 + T3.LEGACY_COLS and len(df) == len(quads)
    assert np.isfinite(df.to_numpy(np.float64)).all()
    assert list(T3.ir_module_features_v3(g, quads, mask, legacy=False).columns) == T3.FEATURE_COLS_V3 + T3.AUX_COLS_V3
    e = T3.ir_module_features_v3(g, [], mask)
    assert len(e) == 0 and list(e.columns) == T3.FEATURE_COLS_V3 + T3.AUX_COLS_V3 + T3.LEGACY_COLS


# ----------------------------------------------------------------------------- the v2 saturation failure
def test_saturated_peaks_v2_blind_v3_sees():
    g, mask, quads, boxes, hot = saturated_scene()
    df = T3.ir_module_features_v3(g, quads, mask)
    h = df.iloc[hot]
    assert h["v2_zknn"] == 0.0, f"v2_zknn of the hot module should be 0 on saturated peaks, got {h['v2_zknn']}"
    assert h["v3_zmax"] >= 6.0 and h["v3_zknn_d95"] >= 6.0, (h["v3_zmax"], h["v3_zknn_d95"])
    assert h["v3_hot_excess"] >= 0.1, h["v3_hot_excess"]
    assert 0.25 <= h["v3_hot_frac"] <= 0.40
    assert h["g3_through_long"] > 0.3 and h["g3_n_blobs_norm"] > 0
    normal = df.drop(index=hot)
    assert normal["v3_hot_excess"].max() <= 0.01, normal["v3_hot_excess"].max()
    assert normal["v3_zmax"].abs().max() < 6.0
    assert df["v3_n_nb"].eq(min(int(T3.PARAMS["knn_k"]), len(quads) - 1)).all()
    assert int(df["v3_hot_excess"].idxmax()) == hot and int(df["v3_zknn_d95"].idxmax()) == hot
    assert (df["v3_zmax"] == np.maximum(df["v3_zknn_d99"], df["v3_zknn_d95"])).all()


def test_uniformly_warm_module_is_not_hot():
    """A module that is uniformly 20 levels warmer (the 'warm zone') has no hot excess; a module with a hot blob
    on the normal level has. (The threshold is a rise over the module's OWN median.)"""
    quads, mask, boxes = grid()
    rng = np.random.default_rng(2)
    f = 150.0 + rng.normal(0, 3.0, (H, W))
    warm, blob = 2 * NC + 1, 5 * NC + 4
    x0, y0, x1, y1 = boxes[warm]
    f[y0:y1, x0:x1] += 20.0
    x0, y0, x1, y1 = boxes[blob]
    f[y0 + 20:y0 + 36, x0 + 30:x0 + 60] += 40.0           # 16 x 30 px = 8.7 % of the module
    df = T3.ir_module_features_v3(to_gray(f, mask), quads, mask)
    assert df.loc[warm, "v3_hot_excess"] <= 0.02, df.loc[warm, "v3_hot_excess"]
    assert df.loc[blob, "v3_hot_excess"] >= 0.05, df.loc[blob, "v3_hot_excess"]
    assert int(df["v3_hot_excess"].idxmax()) == blob and int(df["v3_zknn_d99"].idxmax()) == blob
    assert abs(df.loc[warm, "v3_p50"] - df.loc[blob, "v3_p50"] - 20.0) <= 1.5


def test_two_module_image_has_no_knn_z():
    quads, mask, boxes = grid(nr=1, nc=2)
    rng = np.random.default_rng(3)
    f = 150.0 + rng.normal(0, 3.0, (H, W))
    x0, y0, x1, y1 = boxes[0]
    f[y0 + 10:y0 + 40, x0 + 10:x0 + 60] += 60.0
    df = T3.ir_module_features_v3(to_gray(f, mask), quads, mask)
    assert len(df) == 2 and (df["v3_n_nb"] == 1).all()
    assert (df[ZK].to_numpy() == 0).all() and (df["v3_zglob_d90"] == 0).all() and (df["v3_zmax"] == 0).all()
    assert df.loc[0, "v3_d95_n"] > df.loc[1, "v3_d95_n"] and df.loc[0, "v3_hot_excess"] > 0.1
    one = T3.ir_module_features_v3(to_gray(f, mask), quads[:1], mask)   # a single module: no neighbour at all
    assert (one["v3_n_nb"] == 0).all() and np.isfinite(one.to_numpy(np.float64)).all()
    assert one.loc[0, "v3_white_excess"] == one.loc[0, "v3_white_frac"]


def test_quad_order_invariance():
    g, mask, quads, _, _ = saturated_scene(seed=4)
    a = T3.ir_module_features_v3(g, quads, mask)
    perm = np.random.default_rng(0).permutation(len(quads))
    b = T3.ir_module_features_v3(g, [quads[i] for i in perm], mask)
    assert np.allclose(a.to_numpy(np.float64)[perm], b.to_numpy(np.float64), atol=1e-9)
    two_pt = [np.array([q[0], q[2]]) for q in quads]                    # labelme 2-point boxes
    c = T3.ir_module_features_v3(g, two_pt, mask)
    assert np.allclose(a.to_numpy(np.float64), c.to_numpy(np.float64), atol=1e-9)


def test_white_core_and_gain_invariance():
    g, mask, quads, boxes, hot = saturated_scene(seed=5)
    rgb = np.repeat((g // 2)[..., None], 3, axis=2).astype(np.uint8)    # nothing white
    x0, y0, x1, y1 = boxes[hot]
    rgb[y0 + 16:y0 + 50, x0 + 10:x0 + 58] = (250, 250, 200)
    df = T3.ir_module_features_v3(g, quads, mask, rgb)
    assert df.loc[hot, "v3_white_excess"] > 0.2 and df.drop(index=hot)["v3_white_frac"].max() == 0.0
    gdf = T3.ir_module_features_v3(g, quads, mask)                      # rgb=None -> R = G = B = gray
    assert gdf.loc[hot, "v3_white_frac"] > 0.2
    raises(ValueError, T3.ir_module_features_v3, g, quads, mask, rgb[:, :-1])
    # the *_n rises and the z's are gain-free: the same scene at 1.6 x contrast
    quads, mask, boxes = grid()
    rng = np.random.default_rng(6)
    s = rng.normal(0, 1.0, (H, W))
    for (bx0, by0, bx1, by1) in boxes:
        s[by0:by1, bx0:bx1] += rng.normal(0, 0.5)
    x0, y0, x1, y1 = boxes[10]
    s[y0 + 10:y0 + 40, x0 + 10:x0 + 60] += 2.0
    # (gains at which the relative MAD floor mad_floor_rel * S is above mad_floor_abs, as on real images)
    lo = T3.ir_module_features_v3(to_gray(140 + 23 * s, mask), quads, mask)
    hi = T3.ir_module_features_v3(to_gray(140 + 36.8 * s, mask), quads, mask)
    assert abs(hi["v3_scale"].iloc[0] / lo["v3_scale"].iloc[0] - 1.6) < 0.12
    assert float(T3.PARAMS["mad_floor_rel"]) * lo["v3_scale"].iloc[0] > float(T3.PARAMS["mad_floor_abs"])
    for c in ("v3_d99_n", "v3_d95_n", "v3_zknn_d95", "v3_hot_excess"):
        assert abs(hi.loc[10, c] / lo.loc[10, c] - 1) <= 0.15, (c, lo.loc[10, c], hi.loc[10, c])


# ----------------------------------------------------------------------------- ECDF references
def _ecdf(fallback):
    rng = np.random.default_rng(7)
    cols = T3.ecdf_cols()
    refs = {}
    for name, scale in (("IR_gray", 1.0), ("IR_pseudo", 2.0), ("IR_pseudo_test", 4.0)):
        refs[name] = TV.build_ecdf(pd.DataFrame({c: rng.normal(0, scale, 4000) for c in cols}), cols)
    return {"refs": refs, "cols": cols, "score_cols": T3.score_cols(), "level_cols": T3.level_cols(),
            "fallback": dict(fallback)}


def test_ecdf_levels_reference_and_fallback():
    assert T3.ecdf_ref("IR_gray", "train") == "IR_gray" and T3.ecdf_ref("IR_gray", "test") == "IR_gray"
    assert T3.ecdf_ref("IR_pseudo", "train") == "IR_pseudo" and T3.ecdf_ref("IR_pseudo", "test") == "IR_pseudo_test"
    raises(ValueError, T3.ecdf_ref, "EO", "train")
    raises(ValueError, T3.ecdf_ref, "IR_gray", "val")
    e = _ecdf({"IR_gray": False, "IR_pseudo": False, "IR_pseudo_test": False})
    rng = np.random.default_rng(8)
    df = pd.DataFrame({c: rng.normal(0, 2.0, 300) for c in T3.ecdf_cols()}, index=np.arange(100, 400))
    sc, lc = T3.score_cols(), T3.level_cols()
    te = T3.ecdf_levels(df, "IR_pseudo", "test", e)
    tr = T3.ecdf_levels(df, "IR_pseudo", "train", e)
    assert list(te.columns) == T3.LEVEL_COLS and te.index.equals(df.index)
    want = TV.ecdf_transform(df[sc[0]].to_numpy(), e["refs"]["IR_pseudo_test"][sc[0]])
    assert np.allclose(te["u3_d99"], want), "('IR_pseudo', 'test') must use the IR_pseudo_test reference"
    assert not np.allclose(te["u3_d99"], tr["u3_d99"])
    assert np.allclose(tr["u3_z95"], TV.ecdf_transform(df[sc[1]].to_numpy(), e["refs"]["IR_pseudo"][sc[1]]))
    assert np.allclose(te["u3_hot"], TV.ecdf_transform(df[sc[2]].to_numpy(), e["refs"]["IR_pseudo_test"][sc[2]]))
    raw = np.mean([TV.ecdf_transform(df[c].to_numpy(), e["refs"]["IR_pseudo_test"][c]) for c in lc], axis=0)
    uv2 = np.mean([TV.ecdf_transform(df[c].to_numpy(), e["refs"]["IR_pseudo_test"][c])
                   for c in ("v2_dself", "v2_zknn")], axis=0)
    assert np.allclose(te["u3_raw"], raw) and np.allclose(te["u_v2"], uv2)
    assert np.allclose(te["u3"], te["u3_raw"]) and np.allclose(te["v3_score"], te["u3"])
    assert te.to_numpy().min() >= 0 and te.to_numpy().max() <= 1
    # the fallback max applies in the flagged reference only
    e2 = _ecdf({"IR_gray": False, "IR_pseudo": False, "IR_pseudo_test": True})
    te2 = T3.ecdf_levels(df, "IR_pseudo", "test", e2)
    tr2 = T3.ecdf_levels(df, "IR_pseudo", "train", e2)
    assert np.allclose(te2["u3"], np.maximum(te2["u3_raw"], te2["u_v2"])) and (te2["u3"] > te2["u3_raw"]).any()
    assert np.allclose(te2["v3_score"], te2["u3"]) and np.allclose(tr2["u3"], tr2["u3_raw"])
    raises(KeyError, T3.ecdf_levels, df.drop(columns=["v2_zknn"]), "IR_gray", "train", e)
    raises(KeyError, T3.ecdf_levels, df, "IR_gray", "train", {"refs": {}, "cols": T3.ecdf_cols()})


def test_second_stage_reference_makes_u3_a_level():
    """build_reference: u3_raw / u_v2 of the reference population itself are uniform levels, so `u3 >= 0.95` is
    the top 5 % by construction (a plain mean of five levels almost never gets there)."""
    rng = np.random.default_rng(9)
    cols = T3.ecdf_cols()
    pop = pd.DataFrame({c: rng.normal(0, 1.0, 6000) for c in cols})
    ref = T3.build_reference(pop)
    assert set(cols) | set(T3.MEAN_KEYS) == set(ref) and ref["u3_mean"]["n"] == 6000
    e = {"refs": {n: ref for n in T3.ECDF_REFS}, "cols": cols, "score_cols": T3.score_cols(),
         "level_cols": T3.level_cols(), "fallback": {n: False for n in T3.ECDF_REFS}}
    lv = T3.ecdf_levels(pop, "IR_pseudo", "test", e)
    plain = np.mean([TV.ecdf_transform(pop[c].to_numpy(), ref[c]) for c in T3.level_cols()], axis=0)
    assert float((plain >= 0.95).mean()) < 0.005
    for c in ("u3_raw", "u_v2", "u3"):
        assert abs(float((lv[c] >= 0.95).mean()) - 0.05) <= 0.004, (c, float((lv[c] >= 0.95).mean()))
        assert abs(float(lv[c].median()) - 0.5) <= 0.02
    order = np.argsort(plain)
    assert (np.diff(lv["u3_raw"].to_numpy()[order]) >= -1e-9).all(), "the second stage must preserve the ranking"
    e["fallback"]["IR_pseudo_test"] = True
    fb = T3.ecdf_levels(pop, "IR_pseudo", "test", e)
    assert np.allclose(fb["u3"], np.maximum(fb["u3_raw"], fb["u_v2"]))


def test_load_ecdf_file():
    T3._load_ecdf.cache_clear()
    p = T3.ecdf_path()
    assert p == V.V2_CACHE / "thermal_v3_ecdf.json"
    if p.exists():
        p.unlink()
    err = raises(FileNotFoundError, T3.load_ecdf)
    assert "S1_thermal" in str(err)
    e = _ecdf({"IR_gray": True, "IR_pseudo": False, "IR_pseudo_test": False})
    V.write_json(p, e)
    T3._load_ecdf.cache_clear()
    assert "u3_mean" in str(raises(KeyError, T3.load_ecdf)), "a file without the second-stage ECDFs is rejected"
    rng = np.random.default_rng(10)
    for k, name in enumerate(T3.ECDF_REFS):
        e["refs"][name] = T3.build_reference(pd.DataFrame({c: rng.normal(0, 1.0 + k, 3000) for c in T3.ecdf_cols()}))
    V.write_json(p, e)
    T3._load_ecdf.cache_clear()
    got = T3.load_ecdf()
    assert set(got["refs"]) == set(T3.ECDF_REFS) and got["fallback"]["IR_gray"] is True
    df = pd.DataFrame({c: np.linspace(-3, 3, 50) for c in T3.ecdf_cols()})
    lv = T3.ecdf_levels(df, "IR_gray", "train")                         # ecdf=None -> the file
    assert np.allclose(lv["u3"], np.maximum(lv["u3_raw"], lv["u_v2"]))
    assert (np.diff(lv["u3_d99"]) >= 0).all()


# ----------------------------------------------------------------------------- off-mask / off-image quads
def test_off_mask_quad_carries_no_evidence():
    """Regression: v1 module_pixels falls back to the whole polygon (background zeros) when < 2 in-mask pixels
    survive, so ONE stray in-mask pixel read as a huge P99 rise (v3_zmax 62 on this scene). Such a module, and a
    quad outside the image, must have v3_n_px = 0 and every feature 0 - the v1 legacy columns included."""
    g, mask, quads, _, hot = saturated_scene(seed=7)
    g = g.copy()
    mask = mask.copy()
    g[2, 300] = 200                                        # one stray foreground pixel in the top margin ...
    mask[2, 300] = True
    stray = np.array([[294, 0], [306, 0], [306, 4], [294, 4]], np.float64)      # ... inside an off-mask quad
    outside = np.array([[700, 600], [760, 600], [760, 640], [700, 640]], np.float64)
    df = T3.ir_module_features_v3(g, quads + [stray, outside], mask)
    n = len(quads)
    zero_cols = T3.FEATURE_COLS_V3 + [c for c in T3.AUX_COLS_V3 if c not in ("v3_n_nb", "v3_scale")] \
        + [c for c in T3.LEGACY_COLS if c != "low_res_flag"]
    for i in (n, n + 1):
        assert df.loc[i, "v3_n_px"] == 0 and (df.loc[i, zero_cols].to_numpy(np.float64) == 0).all(), \
            df.loc[i, zero_cols][df.loc[i, zero_cols] != 0].to_dict()
    assert np.isfinite(df.to_numpy(np.float64)).all()
    assert int(df["v3_hot_excess"].idxmax()) == hot and int(df["v3_zmax"].idxmax()) == hot
    assert (df.loc[:n - 1, "v3_n_px"] > 0).all()
    # in-mask modules are not changed by the rule
    ref = T3.ir_module_features_v3(g, quads, mask)
    assert np.allclose(ref[["v3_d99_n", "v3_p50", "v3_hot_frac"]], df.loc[:n - 1, ["v3_d99_n", "v3_p50", "v3_hot_frac"]])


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
