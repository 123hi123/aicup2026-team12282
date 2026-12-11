# -*- coding: utf-8 -*-
"""CPU unit tests of CNR, the gated challenger of the v20 formula (src/s6cnr_data.py, s6cnr_model.py, s6cnr_train.py,
s6cnr_eval.py): crop geometry and channels, eval copy == the doc-8.4 simulator, training copies, pseudo-labels, fold
components, fold hygiene (LOGO: no held-out-group module in training; cross-fit: no pseudo-label of the fold or of an
adjacent frame), balanced epoch plans, crop store, ONE forward + backward of a tiny randomly initialised model on a toy
batch, gate logic, the approval guard of the training script. Synthetic data only; nothing is trained on real data.

    python tests/test_s6cnr.py
"""
import _env

ROOT = _env.setup()

import v2common as V  # noqa: E402

import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s6v20_core as K  # noqa: E402
import s6cnr_data as D  # noqa: E402
import s6cnr_eval as E  # noqa: E402
import s6cnr_train as T  # noqa: E402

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


def cfg(**cnr) -> dict:
    return V.deep_merge(K.cfg(), {"cnr": cnr})


def rect(x0, y0, x1, y1):
    return [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]


# ----------------------------------------------------------------------------- crops
def test_crop_geometry_and_channels():
    c = cfg()
    cc = c["cnr"]["crop"]
    H, W = cc["out_hw"]
    pal = ramp_palette()
    pal8 = np.clip(np.rint(pal), 0, 255).astype(np.uint8)
    img = np.zeros((H_, W_, 3), np.uint8)
    img[100:172, 100:220] = pal8[220]                      # landscape module 120 x 72 (yellow, min(B,G,R) > 0)
    img[130:136, 110:116] = 255                            # white spot, left part of the module
    img[50:170, 300:360] = pal8[230]                       # portrait module 60 x 120
    img[58:64, 326:332] = 255                              # white spot near its top
    polys = [rect(100, 100, 219, 171), rect(300, 50, 359, 169)]
    crops, ok, med = D.module_crops(img, polys, pal, c)
    assert crops.shape == (2, 3, H, W) and crops.dtype == np.uint8 and ok.all()
    assert med[0] == float(pal8[220].min()) > 50 and med[1] == float(pal8[230].min()) > 50
    mx = cc["margin"] * (W - 1) / (1 + 2 * cc["margin"])
    my = cc["margin"] * (H - 1) / (1 + 2 * cc["margin"])
    assert abs(mx - 18.35) < 0.01 and abs(my - 10.96) < 0.01
    idx = K.index_image(img, pal, 14)
    a = crops[0]
    assert a[0, H // 2, W // 2 + 30] == idx[140, 190] == 220         # idx channel (exact palette colour)
    assert a[1, H // 2, W // 2 + 30] == pal8[220].min()               # w = min(B,G,R)
    assert a[2, H // 2, W // 2 + 30] == 128                           # w - median + 128
    assert a[1, 2, 2] == 0 and a[2, 2, 2] == max(0, 128 - int(pal8[220].min()))  # context outside the module
    yy, xx = np.unravel_index(np.argmax(a[1]), a[1].shape)
    assert a[1, yy, xx] == 255 and 27 <= xx <= 36 and 40 <= yy <= 49, (yy, xx)  # spot at its rectified position
    assert a[2].max() == 255                                          # clipped
    b = crops[1]                                                      # portrait: long side becomes horizontal
    yy, xx = np.unravel_index(np.argmax(b[1]), b[1].shape)
    assert b[1, yy, xx] == 255 and 24 <= xx <= 34 and 44 <= yy <= 54, (yy, xx)
    assert (b[1, int(my) + 3:H - int(my) - 3, int(mx) + 3:W - int(mx) - 3] >= pal8[230].min()).all()
    assert b[1, 2, 2] == 0 and b[0, H // 2, W // 2 + 30] == 230
    # 2-point box = the rectangle of its corners (doc 3.3)
    c2, _, _ = D.module_crops(img, [[[100.0, 100.0], [219.0, 171.0]]], pal, c)
    assert np.array_equal(c2[0], crops[0])


def test_crop_degenerate_and_outside():
    c = cfg()
    pal = ramp_palette()
    img = np.full((H_, W_, 3), 120, np.uint8)
    polys = [[[10.0, 10.0], [50.0, 10.0], [50.0, 10.0], [10.0, 10.0]],      # zero area
             rect(700, 600, 760, 640),                                     # outside the image
             rect(20, 20, 80, 60)]
    crops, ok, med = D.module_crops(img, polys, pal, c)
    assert list(ok) == [False, False, True]
    assert crops[0].max() == 0 and crops[1].max() == 0 and np.isnan(med[1])
    for pts in ([[0, 0], [10, 0], [12, 5], [6, 30], [-2, 8]],              # 5 points -> a quad
                [[0, 0], [8, 1], [9, 40], [-1, 30]], [[0, 0], [50, 0], [52, 20], [1, 18]]):
        q = D.crop_quad(pts)
        n_ = lambda i, j: np.linalg.norm(q[i] - q[j])                     # noqa: E731
        assert q.shape == (4, 2) and n_(1, 0) + n_(2, 3) >= n_(3, 0) + n_(2, 1), (pts, q)


# ----------------------------------------------------------------------------- simulator copies
def synthetic_gray():
    g = np.zeros((H_, W_), np.uint8)
    yy, xx = np.mgrid[0:H_, 0:W_]
    g[50:450, 60:600] = (40 + 0.25 * (xx[50:450, 60:600] - 60)).astype(np.uint8)
    g[200:206, 300:306] = 250
    return g


def test_eval_copy_is_doc_simulator_and_training_copies():
    c = cfg()
    pal = ramp_palette()
    g = synthetic_gray()
    p0 = D.sim_params(c, 123, 0)
    assert p0 == {"lo": 1.0, "hi": 99.0, "q": 95}
    assert np.array_equal(D.render_copy(g, pal, c, p0), K.simulate_pseudo(g, pal, c["sim"]))   # exactly the doc's
    cs = c["cnr"]["sim"]
    seen = set()
    for img_id in (1, 2):
        for cp in range(1, 1 + cs["n_train_copies"]):
            p = D.sim_params(c, img_id, cp)
            assert p == D.sim_params(c, img_id, cp)                               # deterministic
            assert cs["auto_level_lo"][0] <= p["lo"] <= cs["auto_level_lo"][1]
            assert cs["auto_level_hi"][0] <= p["hi"] <= cs["auto_level_hi"][1]
            assert cs["jpeg_quality"][0] <= p["q"] <= cs["jpeg_quality"][1] and isinstance(p["q"], int)
            seen.add((round(p["lo"], 6), round(p["hi"], 6)))
    assert len(seen) == 2 * cs["n_train_copies"]
    polys = [rect(60 + 60 * i, 100, 110 + 60 * i, 180) for i in range(6)]
    recs = D.sim_image_records(g, polys, pal, c, 7)
    assert len(recs) == D.n_copies(c["cnr"])
    f0 = K.image_features(K.simulate_pseudo(g, pal, c["sim"]), polys, pal, c)
    rd = c["neighbours"]["reading"]
    for f in ("peak", "wpeak"):
        assert np.array_equal(recs[0][f], f0[f], equal_nan=True)
    assert np.array_equal(recs[0]["wpeak_k"], f0[f"wpeak_k_{rd}"], equal_nan=True)
    assert recs[0]["crops"].shape == (6, 3, 96, 160) and recs[0]["ok"].all()
    assert any(not np.array_equal(r["crops"], recs[0]["crops"]) for r in recs[1:])


def test_check_eval_copy_against_validation_features():
    c = cfg()
    rd = c["neighbours"]["reading"]
    meta = pd.DataFrame({"key": ["a", "a", "b"], "obj": [0, 1, 0], "peak_c0": [1.0, np.nan, 3.0],
                         "wpeak_c0": [4.0, np.nan, 6.0], "wpeak_k_c0": [0.5, np.nan, np.nan], "n_px": [40, 10, 50]})
    ref = pd.DataFrame({"key": ["a", "a", "b"], "obj": [0, 1, 0], "peak": [1.0, np.nan, 3.0], "wpeak": [4.0, np.nan, 6.0],
                        f"wpeak_k_{rd}": [0.5, np.nan, np.nan], "n_px": [40, 10, 50]})
    V.save_df(ref, K.CACHE / "feats_train_sim.parquet")
    r = D.check_eval_copy(meta, c)
    assert r["checked"] and r["identical"], r
    meta.loc[2, "peak_c0"] = 3.5
    assert not D.check_eval_copy(meta, c)["identical"]
    os.remove(K.CACHE / "feats_train_sim.parquet")
    assert D.check_eval_copy(meta, c) == {"checked": False, "why": f"{K.CACHE / 'feats_train_sim.parquet'} missing "
                                                                   f"(step V20_validate)"}


# ----------------------------------------------------------------------------- pseudo-labels / folds
def test_pseudo_labels():
    score = np.arange(12, dtype=float)                   # 11 = best
    sel = score >= 6                                     # v20 "selected" (top 6)
    scored = np.ones(12, bool)
    scored[8] = False
    cps = [[] for _ in range(12)]
    cps[11] = [10]                                       # counterpart selected
    cps[10] = [11, 3]                                    # one of two counterparts selected
    p = {"n_pos": 4, "neg_pct_max": 0.5, "exclude_unscored": True}
    pl = D.pseudo_labels(score, sel, scored, cps, dict(p, temporal_rule="all"))
    assert [i for i in range(12) if pl[i] == 1] == [9, 11]                 # 10 fails "all", 8 unscored
    assert (pl[:6] == 0).all() and (pl[6:9] == -1).all()                   # pct < 0.5 -> negative; middle ignored
    assert set(np.nonzero(D.pseudo_labels(score, sel, scored, cps, dict(p, temporal_rule="any")) == 1)[0]) == {9, 10, 11}
    assert set(np.nonzero(D.pseudo_labels(score, sel, scored, cps, dict(p, temporal_rule="majority")) == 1)[0]) == {9, 11}
    sc2 = scored.copy()
    sc2[2] = False
    assert D.pseudo_labels(score, sel, sc2, cps, dict(p, temporal_rule="all"))[2] == -1     # unscored: never labelled
    raises(ValueError, D.pseudo_labels, score, sel, scored, cps, dict(p, temporal_rule="bogus"))
    row = {("A", 0): 0, ("A", 1): 1, ("B", 0): 2}
    assert D.counterparts_of([("A", 0, "B", 0, 0.9), ("B", 0, "A", 0, 0.9)], row, 3) == [[2], [], [0]]


def test_components_and_folds():
    keys = [f"k{i:02d}" for i in range(12)]
    pairs = [("k00", "k01"), ("k01", "k02"), ("k02", "k03"), ("k04", "k05"), ("k06", "k07"), ("k07", "k06"),
             ("k99", "k00")]                              # unknown key ignored
    comp = D.components(keys, pairs)
    assert comp["k00"] == comp["k03"] == 0 and comp["k04"] == comp["k05"] and comp["k06"] == comp["k07"]
    assert len(set(comp.values())) == 1 + 2 + 4           # k00-k03, k04-k05 / k06-k07, 4 singletons
    w = {k: 10.0 for k in keys}
    fold = D.assign_folds(comp, w, 3)
    assert fold == D.assign_folds(comp, w, 3)            # deterministic
    for a, b in pairs:
        if a in fold and b in fold:
            assert fold[a] == fold[b]
    load = np.bincount([fold[k] for k in keys], minlength=3)
    assert load.max() - load.min() <= 2 and fold["k00"] == 0     # the largest component first


# ----------------------------------------------------------------------------- pools / hygiene / plans
def synthetic_meta():
    rng = np.random.default_rng(0)
    groups = ["G01"] * 30 + ["G02"] * 40 + ["G05"] * 30
    sim = pd.DataFrame({"row": np.arange(100), "key": [f"train/IR/image/train_{i // 5:04d}.jpg" for i in range(100)],
                        "obj": [i % 5 for i in range(100)], "group": groups, "hot": rng.random(100) < 0.15,
                        "crop_ok": np.ones(100, bool)})
    sim.loc[[3, 33], "hot"] = True
    sim.loc[7, "crop_ok"] = False
    keys = [f"test/IR/image/test_{i:03d}.jpg" for i in range(10)]
    fold_of_key = {k: i % 3 for i, k in enumerate(keys)}
    tk = [keys[i // 6] for i in range(60)]
    test = pd.DataFrame({"row": np.arange(60), "key": tk, "obj": [i % 6 for i in range(60)],
                         "fold": [fold_of_key[k] for k in tk], "pl": rng.choice([1, 0, -1], 60, p=[0.2, 0.5, 0.3]),
                         "crop_ok": np.ones(60, bool)})
    pairs = [(keys[0], keys[3]), (keys[1], keys[4])]     # both inside one fold (0 / 1)
    return sim, test, pairs


def test_logo_and_crossfit_hygiene():
    sim, test, pairs = synthetic_meta()
    cc = cfg()["cnr"]
    p = D.run_pool("logo_G02", sim, test, cc)
    tr = np.concatenate([p["sim_pos"], p["sim_neg"]])
    assert not (sim["group"].to_numpy()[tr] == "G02").any() and 7 not in tr           # no held-out / failed crop
    assert (sim["group"].to_numpy()[p["eval"]] == "G02").all() and len(p["eval"]) == 40
    assert len(p["pl_pos"]) == int((test["pl"] == 1).sum())                           # in_logo: all pseudo-labels
    assert D.check_hygiene(p, sim, test, pairs)["held_out_in_train"] == 0
    bad = dict(p, sim_neg=np.concatenate([p["sim_neg"], [35]]))                       # row 35 is G02
    raises(AssertionError, D.check_hygiene, bad, sim, test, pairs)
    q = D.run_pool("logo_G02", sim, test, V.deep_merge(cc, {"pl": {"in_logo": False}}))
    assert len(q["pl_pos"]) == 0 and len(q["pl_neg"]) == 0
    for k in range(3):
        p = D.run_pool(f"cf_f{k}", sim, test, cc)
        trp = np.concatenate([p["pl_pos"], p["pl_neg"]])
        assert not (test["fold"].to_numpy()[trp] == k).any()
        assert (test["fold"].to_numpy()[p["eval"]] == k).all()
        assert len(p["sim_pos"]) + len(p["sim_neg"]) == 99                         # all groups, minus the bad crop
        D.check_hygiene(p, sim, test, pairs)
    p = D.run_pool("cf_f1", sim, test, cc)
    leak = dict(p, pl_neg=np.concatenate([p["pl_neg"], np.nonzero(test["fold"].to_numpy() == 1)[0][:1]]))
    raises(AssertionError, D.check_hygiene, leak, sim, test, pairs)                    # a fold-1 pseudo-label
    k4 = test["key"].unique()[4]                                                       # adjacent to fold 1 via a pair
    cross = [(test["key"].unique()[1], test["key"].unique()[2])]                       # fold 1 - fold 2 pair
    raises(AssertionError, D.check_hygiene, p, sim, test, pairs + cross)
    t2 = test.copy()
    t2.loc[t2["key"] == k4, "fold"] = 0                                                # neighbour moved to another fold
    raises(AssertionError, D.check_hygiene, D.run_pool("cf_f1", sim, t2, cc), sim, t2, pairs)
    raises(ValueError, D.run_pool, "logo_G09", sim, test, cc)
    raises(ValueError, D.parse_run, "cf_x")
    assert D.parse_run("cf_f3") == ("cf", 3) and D.parse_run("logo_G04") == ("logo", "G04")
    assert D.run_ids(cc) == ["logo_G01", "logo_G02", "logo_G03", "logo_G04", "cf_f0", "cf_f1", "cf_f2", "cf_f3", "cf_f4"]


def test_epoch_plan_balanced_and_deterministic():
    cc = cfg(train={"sim_pos_repeat": 3, "pl_pos_repeat": 2, "neg_ratio": 1.0, "neg_pl_frac": 0.5},
             sim={"n_train_copies": 4}, tab={"enabled": True, "drop": 0.4})["cnr"]
    pool = {"sim_pos": np.arange(10), "pl_pos": np.arange(100, 105), "sim_neg": np.arange(10, 110),
            "pl_neg": np.arange(200, 250)}
    a = D.epoch_plan(pool, cc, 0, 11)
    b = D.epoch_plan(pool, cc, 0, 11)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["row"], D.epoch_plan(pool, cc, 1, 11)["row"])
    n = len(a["row"])
    assert n == 80 and a["y"].sum() == 40                                   # 30 + 10 positives, 40 negatives
    sim_m, tst_m = a["src"] == D.SRC_SIM, a["src"] == D.SRC_TEST
    assert ((a["y"] == 1) & sim_m).sum() == 30 and ((a["y"] == 1) & tst_m).sum() == 10
    assert ((a["y"] == 0) & sim_m).sum() == 20 and ((a["y"] == 0) & tst_m).sum() == 20
    assert set(a["copy"][sim_m]) <= {1, 2, 3, 4} and (a["copy"][tst_m] == 0).all()   # training copies only
    assert np.isin(a["row"][(a["y"] == 0) & sim_m], pool["sim_neg"]).all()
    assert len(set(a["row"][(a["y"] == 0) & tst_m])) == 20                 # without replacement
    assert 0.3 < a["keep"].mean() < 0.9 and a["fh"].any() and a["fv"].any()
    nopl = D.epoch_plan(dict(pool, pl_pos=np.zeros(0, int), pl_neg=np.zeros(0, int)), cc, 0, 11)
    assert (nopl["src"] == D.SRC_SIM).all() and len(nopl["row"]) == 60
    off = D.epoch_plan(pool, V.deep_merge(cc, {"tab": {"enabled": False}, "train": {"flips": False}}), 0, 11)
    assert not off["keep"].any() and not off["fh"].any() and not off["fv"].any()


def test_crop_store_gather_and_batches():
    cc = cfg(sim={"n_train_copies": 2})["cnr"]
    H, W = cc["crop"]["out_hw"]
    ns, nt = 7, 5
    D.CACHE.mkdir(parents=True, exist_ok=True)
    for cp in range(3):
        a = np.zeros((ns, 3, H, W), np.uint8)
        for r in range(ns):
            a[r] = 10 * cp + r
        np.save(D.sim_crops_path(cp), a)
    t = np.zeros((nt, 3, H, W), np.uint8)
    for r in range(nt):
        t[r] = 200 + r
    np.save(D.TEST_CROPS, t)
    sim = pd.DataFrame({f"p_{f}_c{cp}": np.arange(ns) / 10 + cp for cp in range(3) for f in D.TAB})
    test = pd.DataFrame({f"p_{f}": 0.5 + np.arange(nt) / 100 for f in D.TAB})
    st = D.CropStore(sim, test, cc)
    src = np.array([1, 0, 0, 1, 0], np.int8)
    row = np.array([4, 6, 2, 0, 6], np.int64)
    cp = np.array([0, 2, 1, 0, 0], np.int8)
    x, tab = st.gather(src, row, cp)
    assert [int(v) for v in x[:, 0, 0, 0]] == [204, 26, 12, 200, 6]
    assert np.allclose(tab[:, 0], [0.54, 2.6, 1.2, 0.5, 0.6])
    plan = {"src": src, "row": row, "copy": cp, "y": np.ones(5, np.float32), "fh": np.zeros(5, bool),
            "fv": np.zeros(5, bool), "keep": np.ones(5, bool)}
    bs = list(T.iter_batches(st, plan, 2))
    assert len(bs) == 2 and [int(v) for v in bs[1]["x"][:, 0, 0, 0]] == [12, 200]       # drop_last, order kept
    for p_ in [D.sim_crops_path(i) for i in range(3)] + [D.TEST_CROPS]:
        os.remove(p_)


# ----------------------------------------------------------------------------- model: ONE toy step
def test_toy_forward_backward_tiny_random_model():
    import torch
    import s6cnr_model as M
    torch.manual_seed(0)
    cc = cfg()["cnr"]
    model = M.build_model(cc, pretrained=False, timm_name="convnext_atto")   # tiny, random init, no download
    opt = torch.optim.AdamW(M.param_groups(model, 1e-3, 0.05, 10.0), lr=1e-3)
    assert sorted({round(g["lr"], 12) for g in opt.param_groups}) == [1e-3, 1e-2]
    rng = np.random.default_rng(0)
    H, W = cc["crop"]["out_hw"]
    b = {"x": rng.integers(0, 256, (4, 3, H, W), dtype=np.uint8), "tab": rng.random((4, 3)).astype(np.float32),
         "y": np.array([1, 0, 1, 0], np.float32), "fh": np.array([True, False, True, False]),
         "fv": np.array([False, False, True, True]), "keep": np.array([True, False, True, True])}
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss = T.train_step(model, opt, None, b, torch.device("cpu"), False, 1.0)       # the single forward + backward
    assert np.isfinite(loss) and loss > 0
    grads = {n: p.grad for n, p in model.named_parameters()}
    stem = [n for n in grads if n.startswith("backbone.") and grads[n] is not None]
    assert stem and float(grads[stem[0]].abs().sum()) > 0
    assert float(grads["tab.0.weight"].abs().sum()) > 0 and float(grads["fc.weight"].abs().sum()) > 0
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n.startswith("backbone."))
    model.eval()
    with torch.inference_mode():                                                     # forward only from here on
        x = torch.from_numpy(b["x"])
        f = model.features(x)
        full = model.head(f, torch.from_numpy(b["tab"]), torch.ones(4))
        vis = model.head(f)
        assert full.shape == (4,) and vis.shape == (4,) and not torch.allclose(full, vis)
        assert torch.allclose(model.head(f, torch.from_numpy(b["tab"]), torch.zeros(4)), vis)   # nulled == no tab
    xf = M.apply_flips(x, torch.tensor([True, False, False, True]), torch.tensor([False, True, False, True]))
    assert torch.equal(xf[0], x[0].flip(-1)) and torch.equal(xf[1], x[1].flip(-2)) and torch.equal(xf[2], x[2])
    assert torch.equal(xf[3], x[3].flip(-1).flip(-2)) and torch.equal(M.view(x, "hv"), x.flip(-1).flip(-2))
    lam = M.cosine_lambda(100, 5, 0.01)
    assert abs(lam(0) - 0.2) < 1e-9 and abs(lam(5) - 1.0) < 1e-9 and abs(lam(100) - 0.01) < 1e-9


def test_predict_and_checkpoint_shapes():
    """Inference path of the GPU script on CPU (forward only, tiny random model, synthetic crops): TTA views, the
    full and the visual-only score, row order; checkpoint round trip."""
    import torch
    import s6cnr_model as M
    torch.manual_seed(1)
    cc = cfg(sim={"n_train_copies": 1}, train={"infer_batch": 3, "tta": ["none", "h", "v", "hv"]})["cnr"]
    H, W = cc["crop"]["out_hw"]
    rng = np.random.default_rng(3)
    D.CACHE.mkdir(parents=True, exist_ok=True)
    sims = [rng.integers(0, 256, (6, 3, H, W), dtype=np.uint8) for _ in range(2)]
    for cp, a in enumerate(sims):
        np.save(D.sim_crops_path(cp), a)
    tst = rng.integers(0, 256, (4, 3, H, W), dtype=np.uint8)
    np.save(D.TEST_CROPS, tst)
    sim = pd.DataFrame({f"p_{f}_c{cp}": rng.random(6) for cp in range(2) for f in D.TAB})
    test = pd.DataFrame({f"p_{f}": rng.random(4) for f in D.TAB})
    st = D.CropStore(sim, test, cc)
    model = M.build_model(cc, pretrained=False, timm_name="convnext_atto")
    rows = np.array([5, 0, 3, 2, 1], np.int64)
    src = np.zeros(5, np.int8)
    full, vis = T.predict(model, st, src, rows, np.zeros(5, np.int8), cc, torch.device("cpu"), False)
    assert full.shape == (5,) and vis.shape == (5,) and np.isfinite(full).all() and not np.allclose(full, vis)
    with torch.inference_mode():                                    # reference: same rows, one batch, mean of views
        x = torch.from_numpy(sims[0][rows])
        tab = torch.from_numpy(st.tab_sim[0][rows])
        ref = np.mean([model.head(model.features(M.view(x, v)), tab, torch.ones(5)).numpy()
                       for v in ("none", "h", "v", "hv")], axis=0)
    assert np.allclose(full, ref, atol=1e-4), (full, ref)
    f2, _ = T.predict(model, st, np.ones(2, np.int8), np.array([3, 1]), np.zeros(2, np.int8), cc,
                      torch.device("cpu"), False)
    assert f2.shape == (2,)
    p = D.CACHE / "toy_model.pt"
    T.save_ckpt(p, model, {"run": "toy"})
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck["meta"]["run"] == "toy" and set(ck["state_dict"]) == set(model.state_dict())
    for p_ in [D.sim_crops_path(0), D.sim_crops_path(1), D.TEST_CROPS, p]:
        os.remove(p_)


# ----------------------------------------------------------------------------- gates
def test_blend_and_gate_logic():
    v, cnr = np.array([0.1, 0.5, 0.9, 0.3]), np.array([3.0, -1.0, 0.0, 2.0])
    assert np.allclose(E.blend(v, cnr, 0.25), 0.75 * K.pct(v) + 0.25 * K.pct(cnr))
    cc = cfg()["cnr"]

    def blk(ap, auc):
        return {"mean_ap": ap, "worst_auc": auc}
    blocks = {"v20": blk(0.60, 0.900), "blend_0.25": blk(0.605, 0.95), "blend_0.5": blk(0.62, 0.894),
              "blend_0.75": blk(0.615, 0.93)}
    d = E.g1_decide(blocks, cc)
    assert d["best"] == "blend_0.5" and d["pass_ap"] and not d["pass_auc"] and not d["pass"]
    blocks["blend_0.5"] = blk(0.62, 0.896)
    assert E.g1_decide(blocks, cc)["pass"]
    blocks["blend_0.5"] = blk(0.609, 0.99)                                   # best is 0.75 now: AP gain 0.015
    assert E.g1_decide(blocks, cc)["best"] == "blend_0.75" and E.g1_decide(blocks, cc)["pass"]
    tie = {"v20": blk(0.6, 0.9), "blend_0.25": blk(0.7, 0.9), "blend_0.5": blk(0.7, 0.9), "blend_0.75": blk(0.7, 0.9)}
    assert E.g1_decide(tie, cc)["best_w"] == 0.25                           # ties: the smaller CNR weight
    rate = cc["gate"]["g2_rate"]
    cons = {"v20": {"850": {rate: 0.50}}, "blend_0.5": {"850": {rate: 0.50}}}
    assert E.g2_decide(cons, "blend_0.5", cc)["pass"]                         # not below = pass
    cons["blend_0.5"]["850"][rate] = 0.49
    assert not E.g2_decide(cons, "blend_0.5", cc)["pass"]
    assert E.decide({"pass": True}, {"pass": True})["adopt"]
    assert not E.decide({"pass": True}, {"pass": False})["adopt"]
    assert E.decide({"pass": False}, {"pass": False})["why"] == "G1 failed; G2 failed"


def test_g1_g2_frames():
    c = cfg()
    cc = c["cnr"]
    rng = np.random.default_rng(1)
    n = 200
    groups = np.array(["G01", "G02", "G03", "G04", "G07"])[np.arange(n) % 5]
    sim = pd.DataFrame({"row": np.arange(n), "key": [f"train/IR/image/train_{i // 10:04d}.jpg" for i in range(n)],
                        "obj": np.arange(n) % 10, "group": groups, "hot": rng.random(n) < 0.2,
                        "peak_c0": rng.random(n) * 100, "wpeak_c0": rng.random(n) * 100,
                        "wpeak_k_c0": rng.normal(0, 2, n)})
    sim.loc[sim.index[:8], "hot"] = True
    preds = {}
    for g in cc["runs"]["logo_groups"]:
        s = sim[sim["group"] == g]
        preds[f"logo_{g}"] = pd.DataFrame({"row": s["row"], "run": f"logo_{g}",
                                           "cnr": s["hot"] * 3.0 + rng.normal(0, 1, len(s)),
                                           "cnr_vis": rng.normal(0, 1, len(s))})
    d = E.g1_frame(sim, preds, c)
    assert len(d) == 160 and set(d["group"]) == {"G01", "G02", "G03", "G04"}
    assert np.allclose(d["blend_0.5"], 0.5 * K.pct(d["v20"]) + 0.5 * K.pct(d["cnr"]))
    m = E.g1_metrics(d, c)
    assert m["cnr"]["mean_ap"] > m["cnr_vis"]["mean_ap"] and set(m) == set(E.g1_cols(cc))
    bad = dict(preds)
    bad["logo_G01"] = preds["logo_G02"].assign(run="logo_G01")                 # G02 rows scored by the G01 run
    raises(RuntimeError, E.g1_frame, sim, dict(bad, logo_G02=preds["logo_G01"].assign(run="logo_G02")), c)
    raises(RuntimeError, E.g1_frame, sim, dict(preds, logo_G03=preds["logo_G03"].iloc[:-1]), c)
    test = pd.DataFrame({"row": np.arange(30), "key": [f"k{i // 3}" for i in range(30)], "obj": np.arange(30) % 3,
                         "fold": (np.arange(30) // 3) % 5, "pl": 0, "score": rng.random(30), "sel": False,
                         "label": "solar_panel"})
    cp = {f"cf_f{k}": pd.DataFrame({"row": test.loc[test["fold"] == k, "row"], "run": f"cf_f{k}",
                                    "cnr": rng.random(int((test["fold"] == k).sum())),
                                    "cnr_vis": 0.0}) for k in range(5)}
    d2 = E.g2_frame(test, cp, c)
    assert np.allclose(d2["blend_0.75"], 0.25 * K.pct(d2["v20"]) + 0.75 * K.pct(d2["cnr"]))
    swapped = dict(cp, cf_f0=cp["cf_f1"].assign(run="cf_f0"), cf_f1=cp["cf_f0"].assign(run="cf_f1"))
    raises(RuntimeError, E.g2_frame, test, swapped, c)                         # fold-1 rows scored by the f0 model
    raises(RuntimeError, E.g2_frame, test, dict(cp, cf_f2=cp["cf_f2"].iloc[1:]), c)   # a row without a score
    row = {(f"k{i // 3}", i % 3): i for i in range(30)}
    corr = [("k0", 0, "k1", 0, 0.9), ("k1", 0, "k0", 0, 0.9)]
    cons = E.g2_metrics(d2, corr, row, V.deep_merge(cc, {"gate": {"g2_tops": [30]}}))
    assert cons["v20"]["30"]["pair_rate"] == 1.0 and cons["v20"]["30"]["module_mean_rate"] == 1.0
    sh = E.selection_shift(d2, "blend_0.5", 10)
    assert sum(v["v20"] for v in sh["per_fold"].values()) == 10 and 0 <= sh["overlap"] <= 10
    # the report renders from these pieces (every gate outcome)
    g1 = {"blocks": m, "decide": E.g1_decide(m, cc), "reproduction": {"checked": False}}
    full = E.g2_metrics(d2, corr, row, cc)
    best = g1["decide"]["best"]
    g2 = {"consistency": full, "decide": E.g2_decide(full, best, cc), "shift": E.selection_shift(d2, best, 10)}
    hist = [{"epoch": 0, "loss": 0.5, "sec": 1.0, "img_s": 100.0, "lr_end": 1e-5}]
    runs = {r: {"pool": {"sim_pos": 1, "sim_neg": 2, "pl_pos": 3, "pl_neg": 4, "eval": 5}, "n_scored": 5, "epochs": 1,
                "steps": 7, "history": hist, "sec_train": 1.0, "peak_gb": 0.1} for r in D.run_ids(cc)}
    res = {"config": cc, "time": "now", "adjacency": "all_test", "g1": g1, "g2": g2,
           "decision": E.decide(g1["decide"], g2["decide"]), "runs": runs, "submission": None}
    md = E.render_md(res)
    assert "KEEP the v20 formula" in md or "ADOPT" in md
    assert "No submission was written" in md or res["decision"]["adopt"]
    assert md.count("| logo_G0") == 4 and "| cf_f4 |" in md


# ----------------------------------------------------------------------------- stale predictions (integrator review)
def test_stale_predictions_are_refused():
    """A C_data re-run does not clear the GPU steps' DONE flags: C_eval must refuse predictions that were made on other
    C_data products (the data fingerprint every training run records in its DONE.json)."""
    cc = cfg(sim={"n_train_copies": 1})["cnr"]
    H, W = cc["crop"]["out_hw"]
    D.CACHE.mkdir(parents=True, exist_ok=True)
    for cp in range(2):
        np.save(D.sim_crops_path(cp), np.zeros((3, 3, H, W), np.uint8))
    np.save(D.TEST_CROPS, np.zeros((2, 3, H, W), np.uint8))
    V.save_df(pd.DataFrame({"row": [0, 1, 2]}), D.SIM_META)
    V.save_df(pd.DataFrame({"row": [0, 1]}), D.TEST_META)
    V.write_json(D.FOLDS_JSON, {"n_folds": 5})
    fp = D.data_fingerprint(cc)
    assert fp == D.data_fingerprint(cc) and len(fp) == 64
    runs = ["logo_G01", "cf_f0"]
    try:
        for r in runs:
            V.save_df(pd.DataFrame({"row": [0], "run": [r], "cnr": [0.1], "cnr_vis": [0.2]}), T.pred_path(r))
            V.write_json(T.run_dir(r) / "DONE.json", {"run": r, "data_fingerprint": fp})
        assert set(E.load_preds(runs, cc)) == set(runs)
        V.write_json(T.run_dir("cf_f0") / "DONE.json", {"run": "cf_f0"})            # a run without a fingerprint
        assert raises(SystemExit, E.load_preds, runs, cc).code == 2
        V.write_json(T.run_dir("cf_f0") / "DONE.json", {"run": "cf_f0", "data_fingerprint": fp})
        V.save_df(pd.DataFrame({"row": [0, 1, 2], "x": [1, 2, 3]}), D.SIM_META)    # C_data re-run: new products
        assert D.data_fingerprint(cc) != fp
        assert raises(SystemExit, E.load_preds, runs, cc).code == 2
        os.remove(T.pred_path("logo_G01"))
        assert raises(SystemExit, E.load_preds, runs, cc).code == 2                   # missing
    finally:
        for p_ in [D.sim_crops_path(0), D.sim_crops_path(1), D.TEST_CROPS, D.SIM_META, D.TEST_META, D.FOLDS_JSON,
                   T.pred_path("cf_f0"), T.pred_path("logo_G01")] + [T.run_dir(r) / "DONE.json" for r in runs]:
            if os.path.exists(p_):
                os.remove(p_)


# ----------------------------------------------------------------------------- approval guard
def test_training_requires_explicit_approval():
    old = os.environ.pop(T.APPROVAL_ENV, None)
    try:
        e = raises(SystemExit, T.require_approval)
        assert e.code == 2
        e = raises(SystemExit, T.main, ["--run", "logo_G01"])                  # refused before torch / data / GPU
        assert e.code == 2
        os.environ[T.APPROVAL_ENV] = "0"
        assert raises(SystemExit, T.require_approval).code == 2
        os.environ[T.APPROVAL_ENV] = "1"
        T.require_approval()                                                   # approved: no exit
        os.environ.pop("AICUP_GPU_LOCK_HELD", None)
        raises(RuntimeError, T.main, ["--run", "logo_G01"])                    # ... and still needs the GPU lock
    finally:
        os.environ.pop(T.APPROVAL_ENV, None)
        if old is not None:
            os.environ[T.APPROVAL_ENV] = old
    raises(ValueError, T.main, ["--run", "bogus"])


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
