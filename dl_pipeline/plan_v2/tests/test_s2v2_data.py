# -*- coding: utf-8 -*-
"""CPU unit tests of src/s2v2_data.py and src/s2v2_detect.py (SCHEMAS_V2.md sections 6.1, 6.2, WP-C): the pure item
plan (R8, cross-fitting, AGC share, determinism), blackout / branch_image, run / checkpoint / part paths,
v2_train_args, the round-2 skip link, raw-poly parts and merge_parts. Synthetic data only (no dataset, no GPU).

    python tests/test_s2v2_data.py      # or: python -m pytest -q tests/test_s2v2_data.py
"""
import _env

ROOT = _env.setup()

# a v1.yaml stub with values v2 must NOT inherit (v1 train_args reads stage2.models.ir_* from it); written before
# v2common is imported, i.e. before the write guard protects the (temp) plan_v1 tree
_V1_YAML = ROOT / "plan_v1" / "configs" / "v1.yaml"
if not _V1_YAML.exists():
    _V1_YAML.parent.mkdir(parents=True, exist_ok=True)
    _V1_YAML.write_text(
        "seed: 7\n"
        "stage2:\n"
        "  models:\n"
        "    ir_seg: {weights: yolo11x-seg.pt, imgsz: 320, batch: 3, epochs: 99, workers: 2, close_mosaic: 77}\n"
        "    ir_obb: {weights: yolo11x-obb.pt, imgsz: 352, batch: 5, epochs: 98, workers: 3, close_mosaic: 66,\n"
        "             overrides: {hsv_s: 0.9, hsv_v: 0.9}}\n", encoding="utf-8")

import v2common as V  # noqa: E402

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

N_STEMS = 50
STEMS = [f"train_{i:04d}" for i in range(N_STEMS)]
_FOLDS = V.folds_path()
if not _FOLDS.exists():                                    # strict folds of the fake tree: fold = index % 5
    _FOLDS.parent.mkdir(parents=True, exist_ok=True)
    _FOLDS.write_text(json.dumps({"fold_of": {s: i % 5 for i, s in enumerate(STEMS)},
                                  "meta": {"segment_of": {s: f"G01_s{i:03d}" for i, s in enumerate(STEMS)}}}),
                      encoding="utf-8")

import s2v2_data as D  # noqa: E402
import s2v2_detect as T  # noqa: E402
import v2_preproc as VP  # noqa: E402

C = V.C
CFG = V.cfg()
ROUNDS = (1, 2)


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def fake_fold(n_train=832, n_val=214, n_anom=359, seed=0):
    """A v1-sized fold: stems, hotspot stems, groups (G01..G12)."""
    rng = np.random.default_rng(seed)
    train = [f"train_{i:04d}" for i in range(n_train)]
    val = [f"train_{i:04d}" for i in range(n_train, n_train + n_val)]
    anom = set(rng.choice(train, size=n_anom, replace=False).tolist())
    groups = {s: f"G{int(rng.integers(1, 13)):02d}" for s in train + val}
    return train, val, anom, groups


def fake_pl(n=60, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        stem = f"test_{i:03d}"
        out.append({"stem": stem, "domain": "IR_gray" if i % 2 == 0 else "IR_pseudo", "pl_fold": V.pl_fold(stem),
                    "used_det": bool(i % 5 != 0), "n_hardneg": int(i % 4 == 1) * int(rng.integers(1, 4))})
    return out


# ============================================================================ plan_items
def test_plan_items_round1_composition_and_agc_share():
    train, val, anom, groups = fake_fold()
    p = D.plan_items(1, 0, train, val, anom, groups, fake_pl(), CFG)
    aug = CFG["stage2"]["aug"]
    c = p["counts"]
    assert c["orig"] == 832 and c["agc_anom"] == 359 * (int(aug["anomaly_oversample"]) - 1)
    assert c["agc_extra"] == int(aug["agc_extra_imgs"]) and c["paste"] == int(aug["hotspot_paste_imgs"])
    assert c["pl"] == 0 and c["pl_agc"] == 0, "round 1 must not contain pseudo-labelled test images"
    assert p["n_train"] == sum(c.values()) == len(p["train"])
    assert 0.40 <= p["agc_share"] <= 0.50, p["agc_share"]
    names = [it["name"] for it in p["train"]]
    assert len(set(names)) == len(names)
    kinds = {it["name"]: it["kind"] for it in p["train"]}
    assert all(kinds[f"{s}__agc"] == "agc_anom" for s in anom)
    extra = [it for it in p["train"] if it["kind"] == "agc_extra"]
    assert all(it["name"] == f"{it['base']}__agcx" and it["base"] not in anom for it in extra)
    assert len({it["base"] for it in extra}) == len(extra), "agc_extra is sampled without replacement"
    assert [it["name"] for it in p["train"] if it["kind"] == "paste"][:2] == ["paste_0000", "paste_0001"]
    for k in ("agc_anom", "agc_extra", "paste"):
        assert [it["idx"] for it in p["train"] if it["kind"] == k] == list(range(c[k]))
    # normal groups are drawn ~3x as often
    pool = [s for s in train if s not in anom]
    share = lambda xs: np.mean([groups[s] in D.NORMAL_GROUPS for s in xs])  # noqa: E731
    assert share([it["base"] for it in extra]) > share(pool) + 0.05


def test_plan_items_val_is_fold_originals_only():
    train, val, anom, groups = fake_fold(200, 50, 80)
    for rnd in ROUNDS:
        p = D.plan_items(rnd, 1, train, val, anom, groups, fake_pl(), CFG)
        vn = [it["name"] for it in p["val"]]
        assert vn == sorted(val) and p["n_val"] == len(val)
        assert not any(n.startswith("pl__") or n.startswith("test_") or "__" in n for n in vn)
        assert all(it["kind"] == "val" and it["split"] == "train" for it in p["val"])
        assert not ({it["base"] for it in p["train"]} & set(val)), "a fold-val stem leaked into the train list"
    # leaks are refused
    raises(ValueError, D.plan_items, 1, 0, train, val + train[:1], anom, groups, [], CFG)
    bad = [{"stem": val[0], "domain": "IR_gray", "pl_fold": 3, "used_det": True, "n_hardneg": 0}]
    raises(ValueError, D.plan_items, 2, 0, train, val, anom, groups, bad, CFG)
    raises(ValueError, D.plan_items, 3, 0, train, val, anom, groups, [], CFG)


def test_plan_items_round2_crossfit_repeats_and_twins():
    train, val, anom, groups = fake_fold(200, 50, 80)
    pl = fake_pl(120)
    by = {r["stem"]: r for r in pl}
    rep = int(CFG["stage2"]["pseudo"]["hardneg_repeat"])
    assert rep >= 2 and bool(CFG["stage2"]["pseudo"]["crossfit"])
    seen_any_fold = set()
    for fold in range(5):
        p = D.plan_items(2, fold, train, val, anom, groups, pl, CFG)
        pls = [it for it in p["train"] if it["kind"] == "pl"]
        bases = {it["base"] for it in pls}
        seen_any_fold |= bases
        assert bases == {r["stem"] for r in pl if r["used_det"] and r["pl_fold"] != fold}
        assert all(by[b]["pl_fold"] != fold and by[b]["used_det"] for b in bases)
        for b in bases:
            names = sorted(it["name"] for it in pls if it["base"] == b)
            want = [f"pl__{b}"] + ([f"pl__{b}__r{j}" for j in range(1, rep)] if by[b]["n_hardneg"] > 0 else [])
            assert names == sorted(want), (names, want)
        tw = [it for it in p["train"] if it["kind"] == "pl_agc"]
        assert tw and all(by[it["base"]]["domain"] == "IR_gray" and it["base"] in bases and
                          it["name"] == f"pl__{it['base']}__agc" for it in tw)
        n_gray = sum(by[b]["domain"] == "IR_gray" for b in bases)
        assert 0 < len(tw) < n_gray, "pl_gray_agc_p = 0.5 must twin some, not all, gray images"
        assert [it["idx"] for it in tw] == list(range(len(tw)))
        assert all(it["split"] == "test" for it in pls + tw)
        assert p["pseudo_share"] > p["agc_share"]
        assert not any(it["name"].startswith("pl__") for it in p["val"])
    assert seen_any_fold == {r["stem"] for r in pl if r["used_det"]}
    # crossfit off -> every used_det image in every fold
    cfg2 = V.deep_merge(CFG, {"stage2": {"pseudo": {"crossfit": False}}})
    p = D.plan_items(2, 0, train, val, anom, groups, pl, cfg2)
    assert {it["base"] for it in p["train"] if it["kind"] == "pl"} == {r["stem"] for r in pl if r["used_det"]}
    # an empty pseudo-label set = the round-1 composition (other AGC realisations)
    p0 = D.plan_items(2, 0, train, val, anom, groups, [], CFG)
    p1 = D.plan_items(1, 0, train, val, anom, groups, [], CFG)
    assert p0["counts"] == p1["counts"] and p0["counts"]["pl"] == 0


def test_plan_items_deterministic():
    train, val, anom, groups = fake_fold(200, 50, 80)
    pl = fake_pl()
    a = D.plan_items(2, 0, train, val, anom, groups, pl, CFG)
    b = D.plan_items(2, 0, list(reversed(train)), list(reversed(val)), set(anom), dict(groups), list(reversed(pl)),
                     CFG)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), "order of the inputs must not matter"
    ex = lambda p: [it["base"] for it in p["train"] if it["kind"] == "agc_extra"]  # noqa: E731
    cfg_small = V.deep_merge(CFG, {"stage2": {"aug": {"agc_extra_imgs": 40}}})
    r1 = D.plan_items(1, 0, train, val, anom, groups, pl, cfg_small)
    r2 = D.plan_items(2, 0, train, val, anom, groups, pl, cfg_small)
    f1 = D.plan_items(1, 1, train, val, anom, groups, pl, cfg_small)
    assert ex(r1) != ex(r2) and ex(r1) != ex(f1), "round and fold are part of the seed"
    assert ex(r1) == ex(D.plan_items(1, 0, train, val, anom, groups, pl, cfg_small))
    cfg_seed = V.deep_merge(cfg_small, {"seed": int(CFG["seed"]) + 1})
    assert ex(r1) != ex(D.plan_items(1, 0, train, val, anom, groups, pl, cfg_seed))


def test_plan_items_small_pools():
    # fewer hotspot-free stems than agc_extra_imgs: all of them, once; no hotspot at all: no paste slots
    train, val, anom, groups = fake_fold(30, 10, 25)
    p = D.plan_items(1, 0, train, val, anom, groups, [], CFG)
    assert p["counts"]["agc_extra"] == 5 and p["counts"]["agc_anom"] == 25
    p = D.plan_items(1, 0, train, val, set(), groups, [], CFG)
    assert p["counts"]["paste"] == 0 and p["counts"]["agc_anom"] == 0
    cfg3 = V.deep_merge(CFG, {"stage2": {"aug": {"anomaly_oversample": 3}}})
    p = D.plan_items(1, 0, train, val, anom, groups, [], cfg3)
    s = sorted(anom)[0]
    assert {f"{s}__agc", f"{s}__agc2"} <= {it["name"] for it in p["train"]} and p["counts"]["agc_anom"] == 50


# ============================================================================ pseudo-label tables
def test_load_pl_and_objects():
    quad = [[10.0, 10.0], [50.0, 10.0], [50.0, 40.0], [10.0, 40.0]]
    pj = C.poly_to_json(np.array(quad))
    rows = pd.DataFrame({"key": ["test/IR/image/test_001.jpg"] * 3, "stem": ["test_001"] * 3, "poly": [pj] * 3,
                         "label": ["solar_panel", "hotspot", None], "pl_kind": ["panel", "pos", "amb"]})
    im = pd.DataFrame({"key": ["test/IR/image/test_001.jpg"], "stem": ["test_001"], "domain": ["IR_pseudo"],
                       "pl_fold": [V.pl_fold("test_001")], "ready": [True], "used_det": [True], "n_hardneg": [0]})
    assert D.pl_signature() is None
    raises(FileNotFoundError, D.load_pl)
    V.save_df(im, V.PL_DIR / D.PL_IMAGES)
    V.save_df(rows, V.PL_DIR / D.PL_TABLE)
    assert D.pl_signature() is None, "summary.json is part of the pseudo-label set"
    V.write_json(V.PL_DIR / "summary.json", {"r2_skip": False})
    sig = D.pl_signature()
    assert sig is not None
    V.write_json(V.PL_DIR / "summary.json", {"r2_skip": True, "time": "later", "signature": "other"})
    V.save_df(rows, V.PL_DIR / D.PL_TABLE)                 # identical re-run of S2_pseudo: same identity
    assert D.pl_signature() == sig, "a rewritten summary / identical tables must not invalidate the datasets"
    recs, by = D.load_pl()
    assert recs == [{"stem": "test_001", "domain": "IR_pseudo", "pl_fold": V.pl_fold("test_001"), "used_det": True,
                     "n_hardneg": 0}]
    objs, amb = D.pl_objects(by["test_001"])
    assert [o["label"] for o in objs] == ["solar_panel", "hotspot"] and amb == [quad] and objs[0]["points"] == quad
    assert len(D.D1.label_lines(objs, "IR", "obb")) == 2 and len(D.D1.label_lines(objs, "IR", "seg")) == 2
    raises(ValueError, D.pl_objects, [{"poly": quad, "label": None, "pl_kind": "panel"}])
    V.save_df(rows.drop(columns=["pl_kind"]), V.PL_DIR / D.PL_TABLE)
    raises(KeyError, D.load_pl)
    V.save_df(rows, V.PL_DIR / D.PL_TABLE)


# ============================================================================ images
def test_blackout_zeroes_exactly_the_quad():
    img = np.full((60, 80, 3), 200, np.uint8)
    quad = [[10, 20], [30, 20], [30, 40], [10, 40]]
    out = D.blackout(img, [quad], 0.0)
    exp = np.zeros((60, 80), bool)
    exp[20:41, 10:31] = True
    assert out.shape == img.shape and (img == 200).all(), "the input must not be modified"
    assert ((out == 0).all(axis=2) == exp).all() and (out[~exp] == 200).all()
    g = D.blackout(img[..., 0], [quad], 0.0)
    assert g.ndim == 2 and ((g == 0) == exp).all()
    grown = D.blackout(img[..., 0], [quad], 1.0) == 0
    exp1 = np.zeros((60, 80), bool)
    exp1[19:42, 10:31] = True
    exp1[20:41, 9:32] = True
    assert (grown == exp1).all(), "dilate_px = 1 adds the pixels within 1 px (Euclidean)"
    two = D.blackout(img, [quad, [[50, 5], [60, 5], [60, 10], [50, 10]]], 0.0)
    assert (two[5:11, 50:61] == 0).all() and (two[20:41, 10:31] == 0).all() and int((two == 0).all(2).sum()) == \
        21 * 21 + 6 * 11
    assert (D.blackout(img, [], 2.0) == img).all()
    # a rotated quad: every zeroed pixel centre lies inside (or within rounding of) the quad
    rot = np.array([[40.0, 10.0], [70.0, 25.0], [60.0, 45.0], [30.0, 30.0]])
    z = (D.blackout(img, [rot], 0.0) == 0).all(axis=2)
    assert abs(int(z.sum()) - C.poly_area(rot)) <= 0.15 * C.poly_area(rot)
    raises(ValueError, D.blackout, img, [[[0, 0], [1, 1]]], 0.0)


def _scene():
    rng = np.random.default_rng(3)
    H, W = 128, 160
    mask = np.zeros((H, W), bool)
    for r in range(3):
        for c in range(4):
            mask[8 + r * 40:8 + r * 40 + 34, 6 + c * 38:6 + c * 38 + 32] = True
    gray = rng.integers(90, 180, size=(H, W)).astype(np.uint8)
    gray[50:60, 50:60] = 240
    return gray, mask, {"short_med": 32.0, "long_med": 34.0, "n_quads": 12, "scale_src": "quads"}


def test_branch_image():
    gray, mask, scale = _scene()
    pg = D.branch_image("obbg", gray, mask, scale)
    assert pg.shape == gray.shape + (3,) and pg.dtype == np.uint8
    assert (pg[~mask] == 0).all() and all((pg[..., c][mask] == gray[mask]).all() for c in range(3))
    d3 = VP.ir_detrend3(gray, mask, scale)
    for br in ("seg", "obb"):
        out = D.branch_image(br, gray, mask, scale)
        assert (out == d3).all() and (out[~mask] == 0).all()
    assert not (d3 == pg).all(), "detrend3 and pure_gray are different inputs"
    assert (D.input_image("pure_gray", gray, mask, scale) == pg).all()
    raises(ValueError, D.branch_image, "eo", gray, mask, scale)
    raises(ValueError, D.input_image, "detrend3", gray[:, :-1], mask, scale)
    # the write / read path keeps the channel order of the Stage-1 caches (V.imwrite of [ch0, ch1, ch2] -> imread)
    import cv2
    p = V.SCRATCH / "t_branch_image.png"
    V.imwrite(p, d3)
    stored = cv2.imread(str(p), cv2.IMREAD_COLOR)
    assert (stored == d3[..., ::-1]).all()
    V.imwrite(p, np.ascontiguousarray(D.blackout(stored, [], 0.0)[..., ::-1]))
    assert (cv2.imread(str(p), cv2.IMREAD_COLOR) == stored).all(), "re-writing a stored image must be lossless"


def test_v1_planner_patches_are_scoped():
    import reasonbank as RB
    before = (D.D1.aug_cfg, D.D1.seed, RB.cause_of_reason)
    with D._v1_planner(1):
        a = D.D1.aug_cfg()
        assert a["hotspot_paste_imgs"] == int(CFG["stage2"]["aug"]["hotspot_paste_imgs"])
        assert a["colormap_imgs"] == 0 and a["max_swaps"] == int(CFG["stage2"]["aug"]["max_swaps"])
        s1 = D.D1.seed()
    with D._v1_planner(2):
        assert D.D1.seed() != s1, "round 2 plans other paste images than round 1"
    assert (D.D1.aug_cfg, D.D1.seed, RB.cause_of_reason) == before


# ============================================================================ paths
def test_paths_are_pairwise_distinct():
    combos = [(r, b) for r in ROUNDS for b in V.BRANCHES]
    for fn in (T.run_dir, T.ckpt_dir, D.dataset_dir, T.train_stage):
        vals = [fn(r, b, 0) for r, b in combos]
        assert len(set(vals)) == 6, (fn.__name__, vals)
        assert fn(1, "obb", 0) != fn(1, "obb", 1)
    assert T.ckpt_dir(1, "seg", 3) == V.CKPT / "det_ir_detrend_r1" / "seg" / "fold3"
    assert T.ckpt_dir(1, "obb", 3) == V.CKPT / "det_ir_detrend_r1" / "obb" / "fold3"
    assert T.ckpt_dir(1, "obbg", 3) == V.CKPT / "det_ir_puregray_r1" / "obbg" / "fold3"
    assert T.ckpt_dir(2, "obbg", 3) == V.CKPT / "det_ir_selftrain_r2" / "obbg" / "fold3"
    assert T.run_dir(2, "obbg", 4) == V.SCRATCH / "runs" / "det_ir_obbg_r2" / "fold4"
    assert D.dataset_dir(2, "seg", 1) == V.SCRATCH / "yolo" / "IR_seg_r2" / "fold1"
    assert D.data_yaml(2, "seg", 1) == D.dataset_dir(2, "seg", 1) / "data.yaml"
    assert D.extras_dir(1, 2) == V.SCRATCH / "yolo" / "IR_extras" / "r1" / "fold2" != D.extras_dir(2, 2)
    assert T.train_stage(2, "obbg", 4) == "STAGE_2_IR_obbg_r2_f4"
    for p in (T.run_dir(1, "seg", 0), T.ckpt_dir(2, "seg", 0), D.dataset_dir(1, "obb", 0), D.extras_dir(2, 0),
              D.pl_dir()):
        assert not V.under_v1(p) and V.V2 in p.parents
    raises(ValueError, T.run_dir, 3, "seg", 0)
    raises(ValueError, T.ckpt_dir, 1, "eo", 0)
    # v1 names must not collide with the v2 ones (one shared Ultralytics run dir was the v1 trap)
    import stage2_detect as SD1
    assert SD1.run_dir("IR", "obb", 0) not in [T.run_dir(r, b, 0) for r, b in combos]


def test_part_name_round_trip():
    for which, views in (("oof", V.VIEWS), ("test", ("orig",))):
        for r in ROUNDS:
            for b in V.BRANCHES:
                for k in (0, 4, 12):
                    for v in views:
                        p = T.part_path(which, r, b, k, v)
                        assert p.parent == (V.OOF if which == "oof" else V.TEST) / "parts" / "det_raw_polys"
                        assert T.PART_RE.match(p.stem), p.name
                        assert T.parse_part(p.name) == {"branch": b, "round": r, "fold": k, "view": v}
                        assert T.parse_part(p.stem) == T.parse_part(p)
    assert T.part_path("oof", 2, "obbg", 3, "agc").name == "IR_obbg_r2_f3_agc.parquet"
    assert T.part_path("test", 1, "seg", 0).name == "IR_seg_r1_f0.parquet"
    for bad in ("IR_seg_f0", "EO_seg_r1_f0", "IR_obbg_r3_f0", "IR_obb_r1_f0_agcx", "IR_obb_r1_fx"):
        raises(ValueError, T.parse_part, bad)
    raises(ValueError, T.part_path, "test", 2, "seg", 0, "agc")     # the AGC view exists for train images only
    raises(ValueError, T.part_path, "val", 2, "seg", 0)
    assert T.merged_path("oof") == V.OOF / "det_raw_polys.parquet"
    assert T.merged_path("test", 1) == V.TEST / "r1" / "det_raw_polys.parquet"
    assert len(set(T.expected_parts("oof", 2))) == 5 * 3 * 2 and len(T.expected_parts("oof", 1)) == 15
    assert len(T.expected_parts("test", 2)) == 15


# ============================================================================ train args / round-2 skip
def test_v2_train_args():
    s2 = CFG["stage2"]
    assert CFG["schedule"] == "reduced" and s2["r2"]["mode"] == "finetune"
    yml = V.SCRATCH / "yolo" / "x" / "data.yaml"
    seen = set()
    for r in ROUNDS:
        for b in V.BRANCHES:
            for fold in (0, 3):
                a = T.v2_train_args(r, b, fold, yml, None)
                rd = T.run_dir(r, b, fold)
                bc = s2["branches"][b]
                assert (a["project"], a["name"]) == (str(rd.parent), rd.name) and a["exist_ok"] is True
                seen.add((a["project"], a["name"]))
                assert a["data"] == str(yml)
                assert (a["imgsz"], a["batch"], a["workers"], a["cache"]) == \
                    (bc["imgsz"], bc["batch"], bc["workers"], bc["cache"])
                assert a["epochs"] == s2[f"r{r}"]["epochs"][b] and a["patience"] == max(a["epochs"], 100)
                assert a["close_mosaic"] == (s2["r1"]["close_mosaic"][b] if r == 1 else s2["r2"]["close_mosaic"])
                assert a["seed"] == int(CFG["seed"]) + fold
                assert a["hsv_h"] == a["hsv_s"] == a["hsv_v"] == a["bgr"] == 0.0
                assert (a["fliplr"], a["flipud"], a["mosaic"], a["scale"], a["translate"]) == (.5, .5, 1., .3, .1)
                assert a["device"] == 0 and a["amp"] is True and a["max_det"] == int(s2["max_det"])
                ft = s2["r2"]["finetune"]
                if r == 2:
                    assert all(a[k] == v for k, v in ft.items()) and a["optimizer"] == "AdamW"
                else:
                    assert "optimizer" not in a and "lr0" not in a
    assert len(seen) == 12
    a = T.v2_train_args(1, "obb", 0, yml, 3)
    assert a["epochs"] == 3 and a["patience"] == 100
    # nothing of the v1.yaml stub survives (imgsz 352 / batch 5 / workers 3 / close_mosaic 66 / hsv overrides)
    assert V.C.cfg()["stage2"]["models"]["ir_obb"]["imgsz"] == 352, "the v1.yaml stub was not read"
    assert (a["imgsz"], a["batch"], a["workers"], a["close_mosaic"]) == (1024, 8, 16, 8) and a["hsv_s"] == 0.0
    assert T.default_epochs(1, "seg") == s2["r1"]["epochs"]["seg"]


def _args(**k):
    base = dict(force=False, epochs=None, stop_after=None, workers=2, infer_batch=None, post_workers=None)
    base.update(k)
    return argparse.Namespace(**base)


def test_r2_skip_links_round1_weights():
    summ = V.PL_DIR / "summary.json"
    payload = b"round-1 weights of obb fold 0"
    src = T.ckpt_dir(1, "obb", 0) / "best.pt"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(payload)
    V.write_json(summ, {"r2_skip": True})
    assert T.r2_skip_state()[0] is True
    info = T.train(2, "obb", 0, _args())                   # filesystem only: no GPU lock, no torch
    cd = T.ckpt_dir(2, "obb", 0)
    dst = cd / "best.pt"
    assert dst.is_symlink() and os.path.realpath(dst) == os.path.realpath(src) and dst.read_bytes() == payload
    assert info["skipped"] is True and info["reason"] and V.read_json(cd / "train_info.json")["skipped"] is True
    assert V.is_done(T.train_stage(2, "obb", 0)) and not V.is_done(T.train_stage(1, "obb", 0))
    assert V.read_json(V.C.done_flag(T.train_stage(2, "obb", 0)))["skipped"] is True
    assert T.train(2, "obb", 0, _args())["skipped"] is True          # idempotent (flag + link -> skip)
    assert T.train(2, "obb", 0, _args(force=True))["skipped"] is True and dst.is_symlink()
    assert src.read_bytes() == payload and not src.is_symlink(), "the round-1 checkpoint must stay untouched"
    # a later trained round 2 replaces the LINK, never writes through it
    rd = T.run_dir(2, "obb", 0)
    (rd / "weights").mkdir(parents=True, exist_ok=True)
    (rd / "weights" / "last.pt").write_bytes(b"round-2 weights")
    out = T.finalize_train(2, "obb", 0, rd, {})
    assert not dst.is_symlink() and dst.read_bytes() == b"round-2 weights" and src.read_bytes() == payload
    assert out["skipped"] is False and out["selected_from"] == "last.pt" and not list((rd / "weights").glob("*.pt"))
    # ... and with r2_skip still true the next run goes back to the link (the flag says "trained", the table "skip")
    assert T.train(2, "obb", 0, _args())["skipped"] is True and dst.is_symlink() and src.read_bytes() == payload
    # missing round-1 weights -> a clear error, nothing linked
    e = raises(FileNotFoundError, T.train, 2, "seg", 0, _args())
    assert "round-1" in str(e) or "round 1" in str(e)
    assert not (T.ckpt_dir(2, "seg", 0) / "best.pt").exists()
    # r2_skip false -> the real training path, which refuses to start without the GPU lock (R4)
    V.write_json(summ, {"r2_skip": False})
    e = raises(RuntimeError, T.train, 2, "obbg", 0, _args())
    assert "lock" in str(e).lower()
    V.write_json(summ, {"n": 1})
    raises(KeyError, T.r2_skip_state)
    summ.unlink()
    e = raises(FileNotFoundError, T.train, 2, "obbg", 0, _args())
    assert "S2_pseudo" in str(e)
    # round 1 never looks at the pseudo-labels
    e = raises(RuntimeError, T.train, 1, "obbg", 0, _args())
    assert "lock" in str(e).lower()


def test_run_complete_counts_epochs_not_rows():
    """A run killed between the results.csv row and last.pt repeats that epoch after the resume (duplicate row):
    the v1 row count would call it complete one epoch early."""
    rd = V.SCRATCH / "runs" / "rc_test" / "fold0"
    (rd / "weights").mkdir(parents=True, exist_ok=True)
    csv = rd / "results.csv"
    assert not T.run_complete(rd, 4)                       # no csv
    csv.write_text("epoch,metrics/mAP50-95(B)\n1,0.1\n2,0.2\n2,0.2\n3,0.3\n", encoding="utf-8")   # 4 rows, 3 epochs
    (rd / "weights" / "best.pt").write_bytes(b"x")
    assert T.SD1._run_complete(rd, 4)                      # the v1 rule is fooled by the duplicate row
    assert not T.run_complete(rd, 4)
    csv.write_text("epoch,metrics/mAP50-95(B)\n1,0.1\n2,0.2\n2,0.2\n3,0.3\n4,0.4\n", encoding="utf-8")
    assert T.run_complete(rd, 4)
    (rd / "weights" / "best.pt").unlink()
    assert not T.run_complete(rd, 4)                       # weights missing


def test_nms_settings_disable_the_time_limit():
    """The wrapper forces multi_label and a non-binding NMS time limit, and restores the original afterwards."""
    from ultralytics.utils import nms
    seen = []
    orig = nms.non_max_suppression
    nms.non_max_suppression = lambda *a, **k: seen.append(k) or "out"
    try:
        fake = nms.non_max_suppression
        with T.nms_settings(True):
            assert nms.non_max_suppression("pred", 0.01, max_det=5) == "out"
        with T.nms_settings(False):
            nms.non_max_suppression("pred")
        assert nms.non_max_suppression is fake              # restored
    finally:
        nms.non_max_suppression = orig
    assert seen[0] == {"max_det": 5, "multi_label": True, "max_time_img": T.NMS_MAX_TIME_IMG}
    assert seen[1] == {"max_time_img": T.NMS_MAX_TIME_IMG} and T.NMS_MAX_TIME_IMG >= 10


def test_infer_requires_checkpoint_and_valid_view():
    e = raises(FileNotFoundError, T.infer, 1, "seg", 4, "oof", "orig", _args())
    assert "train" in str(e)
    raises(ValueError, T.infer, 1, "seg", 4, "test", "agc", _args())
    assert T.infer_stage(2, "seg", 1, "oof", "agc") == "STAGE_2_IR_seg_r2_f1_agc"
    assert T.infer_stage(2, "seg", 1, "test") == "STAGE_2_IR_seg_r2_f1_test"
    assert T.infer_stems(2, "oof") == ("train", [s for i, s in enumerate(STEMS) if i % 5 == 2])


# ============================================================================ parts / merge
def _rows(stems, n=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in stems:
        for j in range(n):
            x, y = float(rng.uniform(0, 500)), float(rng.uniform(0, 400))
            q = C.order_quad(np.array([[x, y], [x + 40, y], [x + 40, y + 25], [x, y + 25]]))
            rows.append((s, "none" if j % 2 == 0 else "hflip", j % 2, float(rng.uniform(0.01, 1)), q,
                         q if j == 0 else None))
    return rows


def test_part_schema_and_merge():
    import pyarrow.parquet as pq
    fo = V.fold_of()
    assert V.run_folds() == [0, 1, 2, 3, 4]
    val = {k: [s for s in STEMS if fo[s] == k] for k in range(5)}
    tests = [f"test_{i:03d}" for i in range(6)]
    raises(FileNotFoundError, T.merge_parts, "oof", 2)
    n_rows = {"oof": 0, "test": 0}
    for k in range(5):
        for b in V.BRANCHES:
            for v in V.VIEWS:
                empty = (k, b, v) == (3, "obbg", "agc")                  # a part without detections is legal
                df = T.part_frame([] if empty else _rows(val[k], seed=k), "train", 2, b, k, v)
                T.write_part(df, T.part_path("oof", 2, b, k, v))
                n_rows["oof"] += len(df)
            if (k, b) == (4, "obbg"):
                continue                                                 # left out on purpose (see below)
            df = T.part_frame(_rows(tests, seed=10 + k), "test", 2, b, k, "orig")
            T.write_part(df, T.part_path("test", 2, b, k))
            n_rows["test"] += len(df)
    df = T.part_frame(_rows(val[1]), "train", 2, "seg", 1, "agc")
    assert list(df.columns) == T.RAW_COLS == ["key", "split", "mod", "stem", "fold", "arch", "tta", "label", "conf",
                                              "poly", "raw_poly", "branch", "round", "view"]
    assert set(df["arch"]) == {"seg"} and set(df["branch"]) == {"seg"} and set(df["view"]) == {"agc"}
    assert set(T.part_frame(_rows(val[1]), "train", 1, "obbg", 1, "orig")["arch"]) == {"obb"}
    assert set(df["label"]) == {"solar_panel", "hotspot"} and set(df["mod"]) == {"IR"} and set(df["fold"]) == {1}
    assert df["key"].iloc[0] == C.key_of("train", "IR", df["stem"].iloc[0])
    sch = pq.read_schema(T.part_path("oof", 2, "obbg", 3, "agc"))        # the EMPTY part has the full typed schema
    assert sch.names == T.RAW_COLS and str(sch.field("fold").type) == "int64" and \
        str(sch.field("round").type) == "int64" and str(sch.field("conf").type) == "double" and \
        str(sch.field("raw_poly").type) == "string"

    out = T.merge_parts("oof", 2)
    m = pd.read_parquet(out)
    assert out == V.tbl("oof", "det_raw_polys") and list(m.columns) == T.RAW_COLS and len(m) == n_rows["oof"]
    assert set(m["round"]) == {2} and set(m["branch"]) == set(V.BRANCHES) and set(m["view"]) == set(V.VIEWS)
    assert (m["fold"] == m["stem"].map(fo)).all(), "OOF rows come from the image's strict-fold model"
    assert m["raw_poly"].isna().any() and m["raw_poly"].notna().any()
    assert str(m["fold"].dtype) == "int64" and str(m["round"].dtype) == "int64"
    assert not (V.OOF / "r1").exists(), "round-1 parts are not merged by a round-2 merge"

    # a missing part is an error (never a partial merge), and nothing is written
    e = raises(FileNotFoundError, T.merge_parts, "test", 2)
    assert "IR_obbg_r2_f4.parquet" in str(e) and not T.merged_path("test").exists()
    T.write_part(T.part_frame(_rows(tests, seed=99), "test", 2, "obbg", 4, "orig"), T.part_path("test", 2, "obbg", 4))
    n_rows["test"] += len(tests) * 3
    mt = pd.read_parquet(T.merge_parts("test", 2))
    assert len(mt) == n_rows["test"] and set(mt["fold"]) == set(range(5)) and set(mt["view"]) == {"orig"}

    # a part whose rows contradict its name is refused: wrong fold stems / wrong branch column
    good = T.part_frame(_rows(val[0], seed=0), "train", 2, "seg", 0, "orig")
    T.write_part(T.part_frame(_rows(val[1], seed=0), "train", 2, "seg", 0, "orig"), T.part_path("oof", 2, "seg", 0))
    raises(ValueError, T.merge_parts, "oof", 2)
    T.write_part(T.part_frame(_rows(val[0], seed=0), "train", 2, "obb", 0, "orig"), T.part_path("oof", 2, "seg", 0))
    raises(ValueError, T.merge_parts, "oof", 2)
    T.write_part(good, T.part_path("oof", 2, "seg", 0))
    assert len(pd.read_parquet(T.merge_parts("oof", 2))) == n_rows["oof"]
    # round 1 has no AGC parts and its own table
    raises(FileNotFoundError, T.merge_parts, "oof", 1)


def test_cli_parsers():
    assert D.parse_folds("ALL") == [0, 1, 2, 3, 4] and D.parse_folds("0,3") == [0, 3]
    raises(SystemExit, D.parse_folds, "7")
    raises(SystemExit, D.parse_folds, "a")
    assert D.parse_branches(None) == list(V.BRANCHES) and D.parse_branches("obbg") == ["obbg"]
    raises(SystemExit, D.parse_branches, "eo")
    assert T._parse_steps(None, 1) == ["data", "train", "infer_oof", "infer_test"]
    assert T._parse_steps(None, 2) == ["data", "train", "infer_oof", "infer_agc", "infer_test"]
    assert T._parse_steps("merge", 2) == ["merge"]
    raises(SystemExit, T._parse_steps, "fuse", 2)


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
