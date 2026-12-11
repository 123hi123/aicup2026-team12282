# -*- coding: utf-8 -*-
"""CPU unit tests of src/s2v2_pseudo.py (SCHEMAS_V2.md section 6.4, WP-D): module-kind truth table, image
readiness, detector-set selection (`used_det`, amb.max_frac, caps, priority), the round-2 switch and an end-to-end
run on a synthetic round-1 candidates table (thermal features, masks and images are stand-ins; no dataset).

    python tests/test_s2v2_pseudo.py      # or: python -m pytest -q tests/test_s2v2_pseudo.py
"""
import _env

ROOT = _env.setup()

import v2common as V  # noqa: E402

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import s2v2_pseudo as PS  # noqa: E402

C = V.C
CFG = V.cfg()
PC = CFG["stage2"]["pseudo"]


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def quad(x, y, w=40.0, h=60.0):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float64)


def modules(n=40, **over):
    """n cold, detector-silent panel modules; `over` = {column: {row: value}}."""
    df = pd.DataFrame({"f_anom_seg": 0.0, "f_anom_obb": 0.0, "f_anom_obbg": 0.0, "v0_hit": False, "probeb_hit": False,
                       "u3": np.linspace(0.05, 0.60, n), "v3_score": np.linspace(0.05, 0.60, n), "v3_zmax": 0.2,
                       "v3_zknn_d99": 0.2, "v3_zknn_d90": 0.1, "v3_d95_n": 0.1, "v3_d99_n": np.linspace(0.1, 0.3, n),
                       "v3_hot_excess": 0.0}, index=np.arange(n))
    for c, d in over.items():
        for i, v in d.items():
            df.loc[i, c] = v
    return df


HOT = {"f_anom_obb": 0.8, "f_anom_seg": 0.5, "f_anom_obbg": 0.6, "v3_score": 0.99, "u3": 0.99, "v3_zmax": 9.0,
       "v3_zknn_d99": 9.0, "v3_zknn_d90": 5.0, "v3_d95_n": 1.2, "v3_d99_n": 2.0, "v3_hot_excess": 0.3}


def with_rows(spec: dict, n=40):
    over = {}
    for i, vals in spec.items():
        for c, v in vals.items():
            over.setdefault(c, {})[i] = v
    return modules(n, **over)


# ----------------------------------------------------------------------------- classify_modules
def test_pos_with_and_without_v0_requirement():
    df = with_rows({0: HOT, 1: dict(HOT, v0_hit=True, v3_score=0.98)})
    k = PS.classify_modules(df, "IR_pseudo", CFG)                # require_v0.IR_pseudo = true
    assert k[0] == "amb" and k[1] == "pos", k[:2].tolist()       # without the v0 hit the module is only ambiguous
    k = PS.classify_modules(df, "IR_gray", CFG)                  # require_v0.IR_gray = false
    assert k[0] == "pos" and k[1] == "pos"
    assert (k[2:] == "panel").all() and k.name == "pl_kind" and list(k.index) == list(df.index)
    # the pseudo section alone is accepted too
    assert PS.classify_modules(df, "IR_gray", PC).tolist() == k.tolist()
    q = V.deep_merge(PC, {"pos": {"require_v0": {"IR_pseudo": False}}})
    assert PS.classify_modules(df, "IR_pseudo", q)[0] == "pos"


def test_pos_needs_every_gate():
    for col, v in (("f_anom_obb", 0.49), ("f_anom_seg", 0.24), ("f_anom_obbg", 0.34), ("v3_zmax", 3.9),
                   ("v3_d95_n", 0.49)):
        df = with_rows({0: dict(HOT, **{col: v})})
        assert PS.classify_modules(df, "IR_gray", CFG)[0] == "amb", col      # still detector / heat evidence
    # rank gate: rank_max 3, rank_rel 0.05 -> with 40 modules the 4th hottest is no longer pos, with 100 it is
    spec = {i: dict(HOT, v3_score=0.99 - 0.001 * i) for i in range(5)}
    k = PS.classify_modules(with_rows(spec, 40), "IR_gray", CFG)
    assert k[:5].tolist() == ["pos", "pos", "pos", "amb", "amb"]
    k = PS.classify_modules(with_rows(spec, 100), "IR_gray", CFG)
    assert k[:5].tolist() == ["pos"] * 5
    assert PS.heat_rank([0.5, 0.9, 0.9, 0.1]).tolist() == [3, 1, 1, 4] and PS.heat_rank([]).tolist() == []


def test_hardneg():
    cold = {"probeb_hit": True, "v3_d99_n": 0.1}
    df = with_rows({0: cold, 1: dict(cold, f_anom_obb=0.06), 2: dict(cold, v3_zmax=1.6), 3: dict(cold, v3_zknn_d90=1.6),
                    4: dict(cold, v3_hot_excess=0.03), 5: dict(cold, v3_d99_n=5.0), 6: dict(cold, u3=0.96),
                    7: {"probeb_hit": False}})
    k = PS.classify_modules(df, "IR_pseudo", CFG)
    assert k[0] == "hardneg"
    assert k[1] == "panel" and k[2] == "panel" and k[3] == "panel" and k[4] == "panel" and k[5] == "panel"
    assert k[6] == "amb"                                         # a top-5 % module is never a hard negative
    assert k[7] == "panel"
    assert "hardneg" not in set(PS.classify_modules(df, "IR_gray", CFG))        # pseudo-colour only


def test_amb_by_detector_and_by_heat():
    df = with_rows({0: {"f_anom_seg": 0.3},                      # one detector fires, consensus incomplete
                    1: {"f_anom_obbg": 0.25},
                    2: {"u3": 0.95},                             # detectors silent, module hot (level)
                    3: {"v3_zknn_d99": 4.0},                     # detectors silent, module hot (z)
                    4: {"f_anom_obb": 0.24, "u3": 0.94, "v3_zknn_d99": 3.9}})
    for dom in ("IR_gray", "IR_pseudo"):
        k = PS.classify_modules(df, dom, CFG)
        assert k[:5].tolist() == ["amb", "amb", "amb", "amb", "panel"], (dom, k[:5].tolist())
        assert (k[5:] == "panel").all()
    assert len(PS.classify_modules(df.iloc[:0], "IR_gray", CFG)) == 0
    raises(ValueError, PS.classify_modules, df, "EO", CFG)
    raises(KeyError, PS.classify_modules, df.drop(columns=["v3_zmax"]), "IR_gray", CFG)
    raises(KeyError, PS.pcfg, {"foo": 1})


# ----------------------------------------------------------------------------- image_ready
def cand_table(n=6, votes=None):
    votes = [1.0] * n if votes is None else votes
    return pd.DataFrame({"cand_id": np.arange(n), "f_vote": votes, "mask_frac": 1.0,
                         "poly": [C.poly_to_json(quad(10 + 50 * i, 10)) for i in range(n)]})


def test_image_ready():
    allc = cand_table(6)
    K = allc.rename(columns={"cand_id": "cand_id_r1"})
    assert PS.image_ready(K, allc, 0.98, CFG)
    assert not PS.image_ready(K, allc, 0.969, CFG)               # ready.mask_iou = 0.97
    assert not PS.image_ready(K.iloc[:0], allc, 0.99, CFG)       # empty module set
    low = cand_table(6, [1, 1, 1, 1, 1, 0.55]).rename(columns={"cand_id": "cand_id_r1"})
    assert not PS.image_ready(low, allc, 0.99, CFG)              # min f_vote < 0.60
    mid = cand_table(6, [0.8] * 6).rename(columns={"cand_id": "cand_id_r1"})
    assert not PS.image_ready(mid, allc, 0.99, CFG)              # mean f_vote < 0.85
    # an undecided candidate outside K (f_vote in [0.25, 0.60], in the mask, overlapping nobody) voids the image
    extra = pd.DataFrame({"cand_id": [6], "f_vote": [0.4], "mask_frac": [0.9], "poly": [C.poly_to_json(quad(10, 200))]})
    assert not PS.image_ready(K, pd.concat([allc, extra], ignore_index=True), 0.99, CFG)
    for col, v in (("f_vote", 0.2), ("f_vote", 0.7), ("mask_frac", 0.4)):
        e = extra.copy()
        e[col] = v
        assert PS.image_ready(K, pd.concat([allc, e], ignore_index=True), 0.99, CFG), (col, v)
    dup = extra.assign(poly=C.poly_to_json(quad(12, 12)))        # a duplicate of a K member (IoU >= 0.3) is harmless
    assert PS.image_ready(K, pd.concat([allc, dup], ignore_index=True), 0.99, CFG)
    assert PS.image_ready(allc, allc, 0.99, CFG)                 # df_K may carry `cand_id` instead of `cand_id_r1`


def test_cover_iou_and_hits():
    mask = np.zeros((100, 200), bool)
    mask[10:70, 10:110] = True
    qs = [quad(10, 10, 49, 59), quad(60, 10, 49, 59)]            # pixel-centre fill: columns 10..59 and 60..109
    assert abs(PS.cover_iou(qs, mask) - 1.0) < 1e-9
    assert abs(PS.cover_iou(qs[:1], mask) - 0.5) < 1e-9
    assert PS.cover_iou([], mask) == 0.0 and PS.cover_iou([], np.zeros((4, 4), bool)) == 0.0
    h = PS.hit_flags([quad(0, 0), quad(100, 0), quad(200, 0)], [quad(2, 2).tolist(), quad(125, 0).tolist()], 0.5)
    assert h.tolist() == [True, False, False]
    assert PS.hit_flags([quad(0, 0)], [], 0.5).tolist() == [False] and len(PS.hit_flags([], [quad(0, 0)], 0.5)) == 0
    assert PS.hit_flags([quad(0, 0)], [[[0, 0], [40, 60]]], 0.5).tolist() == [True]     # 2-point box (grader rule)


# ----------------------------------------------------------------------------- used_det / r2_skip
def image_table(rows):
    cols = ["stem", "domain", "ready", "n_modules", "n_pos", "n_pos_v0", "n_hardneg", "n_amb", "mean_vote"]
    df = pd.DataFrame(rows, columns=cols)
    df["key"] = [C.key_of("test", "IR", s) for s in df["stem"]]
    return df


def test_used_det_respects_amb_max_frac():
    im = image_table([("a", "IR_pseudo", True, 100, 0, 0, 0, 25, 0.95),      # amb share 0.25 = max_frac: usable
                      ("b", "IR_pseudo", True, 100, 5, 5, 0, 26, 0.95),      # 0.26 > 0.25: not usable, despite 5 pos
                      ("c", "IR_pseudo", False, 100, 3, 3, 0, 0, 0.95),      # not ready
                      ("d", "IR_gray", True, 0, 0, 0, 0, 0, 0.0)])           # no module
    out = PS.select_used_det(im, CFG)
    assert out["used_det"].tolist() == [True, False, False, False]
    assert out["eligible"].tolist() == [True, False, False, False]
    assert out["priority"].tolist() == [0, -1, -1, -1] and out["priority"].dtype == np.int64
    assert abs(out["amb_frac"][1] - 0.26) < 1e-12 and out["amb_frac"][3] == 1.0
    assert list(im.columns) == [c for c in out.columns if c in im.columns]   # input untouched, columns appended


def test_used_det_priority_and_caps():
    rows = [("p0", "IR_pseudo", True, 50, 0, 0, 0, 0, 0.90), ("p1", "IR_pseudo", True, 50, 2, 1, 0, 0, 0.90),
            ("p2", "IR_pseudo", True, 50, 2, 2, 0, 0, 0.90), ("p3", "IR_pseudo", True, 50, 0, 0, 4, 0, 0.90),
            ("p4", "IR_pseudo", True, 50, 0, 0, 0, 0, 0.99), ("g0", "IR_gray", True, 20, 3, 0, 0, 0, 0.90),
            ("g1", "IR_gray", True, 20, 0, 0, 0, 0, 0.95), ("g2", "IR_gray", True, 20, 0, 0, 0, 0, 0.95)]
    im = image_table(rows)
    cfg = V.deep_merge(PC, {"max_images": 100, "max_images_domain": {"IR_gray": 100, "IR_pseudo": 100}})
    out = PS.select_used_det(im, cfg).set_index("stem")
    # (n_pos_v0 desc, n_pos desc, n_hardneg desc, mean_vote desc, stem)
    assert out.sort_values("priority").index.tolist() == ["p2", "p1", "g0", "p3", "p4", "g1", "g2", "p0"]
    assert out["used_det"].all()
    cfg = V.deep_merge(PC, {"max_images": 100, "max_images_domain": {"IR_gray": 1, "IR_pseudo": 2}})
    out = PS.select_used_det(im, cfg).set_index("stem")
    assert sorted(out.index[out["used_det"]]) == ["g0", "p1", "p2"]
    cfg = V.deep_merge(PC, {"max_images": 2, "max_images_domain": {"IR_gray": 100, "IR_pseudo": 100}})
    out = PS.select_used_det(im, cfg).set_index("stem")
    assert sorted(out.index[out["used_det"]]) == ["p1", "p2"]
    assert len(PS.select_used_det(im.iloc[:0], PC)) == 0


def test_r2_skip_threshold():
    def table(n_pseudo, n_gray=200):
        return pd.DataFrame({"domain": ["IR_pseudo"] * n_pseudo + ["IR_gray"] * n_gray, "used_det": True})
    lim = int(PC["min_images_pseudo"])
    assert lim == 40
    assert PS.r2_skip(table(lim - 1), CFG) is True               # gray images do not count
    assert PS.r2_skip(table(lim), CFG) is False
    t = table(lim)
    t.loc[0, "used_det"] = False
    assert PS.r2_skip(t, CFG) is True
    assert PS.r2_skip(table(0), V.deep_merge(PC, {"min_images_pseudo": 0})) is False        # smoke setting


# ----------------------------------------------------------------------------- end to end (stand-in inputs)
class fake_world:
    """Synthetic run: 4 test IR images (2 gray, 2 pseudo) of a 4x3 module grid; thermal_v3, masks and the raw
    images are replaced, the tables / json are really written under the temp plan_v2 tree."""
    STEMS = ["test_g0", "test_g1", "test_p0", "test_p1"]

    def grid(self):
        return [quad(20 + 150 * c, 20 + 150 * r, 140, 140) for r in range(3) for c in range(4)]

    def __enter__(self):
        import thermal_v3 as T3
        import stage3_v2  # noqa: F401  (import check of the v1 base_set module)
        self.T3 = T3
        qs = self.grid()
        rows = []
        for stem in self.STEMS:
            key = C.key_of("test", "IR", stem)
            for i, q in enumerate(qs):
                hot = i == 5
                weak = i == 7 and stem.endswith("1")
                rows.append({"key": key, "split": "test", "mod": "IR", "stem": stem, "view": "orig", "cand_id": i,
                             "poly": C.poly_to_json(q), "f_vote": 1.0, "f_vote_fold": 1.0, "f_fold_frac": 1.0,
                             "f_conf_max": 0.95 - 0.001 * i, "mask_frac": 1.0,
                             "f_anom_seg": 0.6 if hot else (0.3 if weak else 0.0),
                             "f_anom_obb": 0.8 if hot else 0.0, "f_anom_obbg": 0.7 if hot else 0.0})
            # a low-vote duplicate (not in K: NMS / vote) and, for test_g1, an undecided stray module
            rows.append(dict(rows[-1], cand_id=len(qs), f_vote=0.2, f_vote_fold=0.2, f_conf_max=0.3))
            if stem == "test_g1":
                rows.append(dict(rows[-1], cand_id=len(qs) + 1, f_vote=0.4, f_vote_fold=0.4, mask_frac=0.9,
                                 poly=C.poly_to_json(quad(20, 480, 140, 20))))
        V.save_df(pd.DataFrame(rows), PS.r1_candidates_path())
        V.guard_write(V.INH / "v1_subs").mkdir(parents=True, exist_ok=True)
        hs = lambda q: {"label": "hotspot", "points": q.tolist(), "reason": "x"}          # noqa: E731
        v0 = {C.key_of("test", "IR", s): ([hs(qs[5])] if s != "test_p1" else []) for s in self.STEMS}
        pb = {C.key_of("test", "IR", s): [hs(qs[2])] + [{"label": "solar_panel", "points": qs[0].tolist()}]
              for s in self.STEMS}
        V.write_json(V.INH / "v0_official_sub.json", v0)
        V.write_json(V.INH / "v1_subs" / "probeB.json", pb)
        V.guard_write(T3.ecdf_path()).parent.mkdir(parents=True, exist_ok=True)
        V.write_json(T3.ecdf_path(), {"stub": True})
        mask = np.zeros((512, 640), bool)
        for q in qs:
            mask[int(q[0, 1]):int(q[2, 1]) + 1, int(q[0, 0]):int(q[1, 0]) + 1] = True

        def feats(split, stem, view, quads, params=None):
            assert split == "test" and view == "orig"
            n = len(quads)
            f = pd.DataFrame({"v3_zmax": 0.2, "v3_zknn_d99": 0.2, "v3_zknn_d90": 0.1, "v3_d95_n": 0.1,
                              "v3_d99_n": np.linspace(0.2, 0.4, n), "v3_hot_excess": 0.0, "_u": np.linspace(0.1, 0.6, n)},
                             index=np.arange(n))
            cx = np.array([np.asarray(q)[:, 0].mean() for q in quads])
            cy = np.array([np.asarray(q)[:, 1].mean() for q in quads])
            hot = np.flatnonzero((np.abs(cx - qs[5][:, 0].mean()) < 1) & (np.abs(cy - qs[5][:, 1].mean()) < 1))
            f.loc[hot, ["v3_zmax", "v3_zknn_d99", "v3_zknn_d90", "v3_d95_n", "v3_d99_n", "v3_hot_excess", "_u"]] = \
                [9.0, 9.0, 5.0, 1.5, 2.5, 0.3, 0.99]
            cold = np.flatnonzero((np.abs(cx - qs[2][:, 0].mean()) < 1) & (np.abs(cy - qs[2][:, 1].mean()) < 1))
            f.loc[cold, "v3_d99_n"] = 0.05
            return f

        def levels(df, domain, split, ecdf=None):
            assert split == "test" and domain in ("IR_gray", "IR_pseudo")
            return pd.DataFrame({"u3": df["_u"].to_numpy(), "v3_score": df["_u"].to_numpy()}, index=df.index)

        self.old = (T3.features_for_set, T3.ecdf_levels, V.load_mask, V.domain_of, C.read_rgb, PS.test_keys)
        T3.features_for_set, T3.ecdf_levels = feats, levels
        V.load_mask = lambda split, mod, stem: mask
        V.domain_of = lambda key, view="orig": "IR_pseudo" if "_p" in key else "IR_gray"
        C.read_rgb = lambda path: np.full((512, 640, 3), 60, np.uint8)
        PS.test_keys = lambda: [C.key_of("test", "IR", s) for s in self.STEMS + ["test_g9"]]   # g9: no candidates
        return self

    def __exit__(self, *a):
        T3 = self.T3
        T3.features_for_set, T3.ecdf_levels, V.load_mask, V.domain_of, C.read_rgb, PS.test_keys = self.old


def test_run_end_to_end():
    with fake_world():
        summ = PS.run(force=True, workers=1)
        out = PS.outputs()
        rows, im = pd.read_parquet(out["rows"]), pd.read_parquet(out["images"])
        assert list(rows.columns) == PS.ROW_COLS and list(im.columns) == PS.IMG_COLS
        im = im.set_index("stem")
        assert len(im) == 5 and im.loc["test_g9", "n_cands"] == 0 and not im.loc["test_g9", "ready"]
        assert im.loc["test_g0", "ready"] and im.loc["test_p0", "ready"] and im.loc["test_p1", "ready"]
        assert not im.loc["test_g1", "ready"]                    # the undecided stray candidate voids it
        assert (im.loc[["test_g0", "test_p0", "test_p1"], "n_modules"] == 12).all()
        assert im.loc["test_g0", "cover_iou"] > 0.97 and abs(im.loc["test_g0", "mean_vote"] - 1.0) < 1e-12
        # pos: gray always (v0 only recorded); pseudo needs the v0 hit (p0 has it, p1 does not -> amb)
        assert im["n_pos"].to_dict() == {"test_g0": 1, "test_g1": 1, "test_p0": 1, "test_p1": 0, "test_g9": 0}
        assert im.loc["test_p0", "n_pos_v0"] == 1 and im.loc["test_g0", "n_pos_v0"] == 1
        assert im.loc["test_p1", "n_pos_v0_required"] == 0 and im.loc["test_p1", "n_pos_v0_ignored"] == 1
        assert im.loc["test_p1", "n_amb"] == 2                   # the un-cross-checked hot module + the weak seg one
        assert im.loc["test_g1", "n_amb"] == 1
        assert im.loc["test_p0", "n_hardneg"] == 1 and im.loc["test_p1", "n_hardneg"] == 1 and im.loc["test_g0", "n_hardneg"] == 0
        assert im["used_det"].to_dict() == {"test_g0": True, "test_g1": False, "test_p0": True, "test_p1": True,
                                            "test_g9": False}
        assert im.loc["test_p0", "priority"] == 0 and im.loc["test_g9", "priority"] == -1
        assert (im["pl_fold"] == [V.pl_fold(s) for s in im.index]).all()
        # rows: all of K for ready images, only pos / hardneg rows for the others
        n = rows.groupby("stem").size().to_dict()
        assert n == {"test_g0": 12, "test_p0": 12, "test_p1": 12, "test_g1": 1}, n
        g1 = rows[rows["stem"] == "test_g1"].iloc[0]
        assert g1["pl_kind"] == "pos" and g1["label"] == "hotspot" and not g1["image_ready"] and not g1["used_det"]
        assert rows.loc[rows["pl_kind"] == "amb", "label"].isna().all()
        assert set(rows.loc[rows["pl_kind"].isin(["panel", "hardneg"]), "label"]) == {"solar_panel"}
        assert set(rows.loc[rows["pl_kind"] == "pos", "label"]) == {"hotspot"}
        hn = rows[rows["pl_kind"] == "hardneg"]
        assert set(hn["domain"]) == {"IR_pseudo"} and hn["probeb_hit"].all() and (hn["cand_id_r1"] == 2).all()
        pos = rows[rows["pl_kind"] == "pos"]
        assert (pos["cand_id_r1"] == 5).all() and (pos["v3_rank"] == 1).all() and pos["v0_hit"].all()
        assert rows["cand_id_r1"].max() == 11                    # the low-vote duplicate never enters K
        assert rows["pl_fold"].dtype == np.int64 and rows["used_det"].dtype == bool and rows["u3"].dtype == np.float64
        assert set(rows["key"].str.split("/").str[0]) == {"test"}
        # summary
        assert summ["r2_skip"] is True and summ["used_det_images"] == {"IR_gray": 1, "IR_pseudo": 2}
        assert summ["n_pos"] == 3 and summ["per_domain"]["IR_pseudo"]["rows"]["hardneg"] == 2
        assert summ["n_pos_by_domain"]["IR_pseudo"] == {"with_v0_required": 1, "without_v0_required": 2, "as_configured": 1}
        assert summ["n_pos_by_domain"]["IR_gray"]["with_v0_required"] == 2
        assert any("min_pos_warn" in w for w in summ["warnings"]) and any("r2_skip" in w for w in summ["warnings"])
        assert json.loads(out["summary"].read_text(encoding="utf-8"))["signature"] == summ["signature"]
        vis = sorted(p.name for p in out["vis"].glob("*.jpg"))
        assert vis == ["test_g0.jpg", "test_g1.jpg", "test_p0.jpg", "test_p1.jpg"], vis
        # resumable: an unchanged signature reuses the outputs, a changed candidates table recomputes
        t0 = out["rows"].stat().st_mtime_ns
        assert PS.run(force=False, workers=1)["signature"] == summ["signature"] and out["rows"].stat().st_mtime_ns == t0
        c = pd.read_parquet(PS.r1_candidates_path())
        V.save_df(c[c["stem"] != "test_p1"], PS.r1_candidates_path())
        s2 = PS.run(force=False, workers=1)
        assert s2["signature"] != summ["signature"] and s2["used_det_images"]["IR_pseudo"] == 1
        # candidates of a non-test key are refused
        bad = c.copy()
        bad.loc[0, "key"] = C.key_of("train", "IR", "train_0001")
        V.save_df(bad, PS.r1_candidates_path())
        raises(ValueError, PS.run, True, 1)
        PS.r1_candidates_path().unlink()
        e = raises(FileNotFoundError, PS.run, True, 1)
        assert "S2_r1_cands" in str(e)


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
