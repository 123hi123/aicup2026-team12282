# -*- coding: utf-8 -*-
"""Stage 5 shared engine of plan_v2 (SCHEMAS_V2.md section 9.1): table loading / merging on (key, view, cand_id),
a sharded multi-process evaluator with per-DOMAIN result caching, the A / B / mix objective, and the v2 meta /
image-statistics frames. Fork of v1 stage5_engine (text tables, ModResult, summarize, ... are imported from it).

Units. One evaluated image is a (key, view): `uid = key` for view orig and `key + "#agc"` for the AGC copy of a
train IR image (the keying of oof/stage5_pred_*.json). The three domains never share a unit:
    EO        -> EO keys (view orig)
    IR_gray   -> IR keys, view orig (train: all; test: the gray images)
    IR_pseudo -> train: IR keys, view agc; test: the pseudo-colour IR keys (view orig)
Both views of a train IR image share mask and GT, so the two IR views are never summed into one score.

Used by s5v2_search.py (OOF calibration), s5v2_submit.py (test prediction: `test_evaluator`) and s5v2_report.py.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

import v2common as V

import fastscore  # noqa: E402  (v1 modules, read-only; imported AFTER v2common - rule R2)
import stage5_decide as D1  # noqa: E402
import stage5_engine as E1  # noqa: E402

import s5v2_decide as D  # noqa: E402

C = V.C
CLASSES = fastscore.CLASSES                       # solar_panel, hotspot, crack
VARIANTS = E1.VARIANTS                            # exact | robust | blend | sub | mean3 | min3
BASE_COLS = E1.BASE_COLS
DOMAINS = V.DOMAINS
AGC_TAG = "#agc"

# v1 helpers re-exported (the report / submit steps of WP-H use them through this module)
ModResult = E1.ModResult
summarize = E1.summarize
compact = E1.compact
breakdown = E1.breakdown
build_text_tables = E1.build_text_tables
sent_score_fn = E1.sent_score_fn
image_text_entries = E1.image_text_entries
gt_cause_counts = E1.gt_cause_counts
json_hash = E1.json_hash

S5_DEFAULTS = {
    "workers": 20, "search_rounds": 2, "trials": {"EO": 60, "IR_gray": 150, "IR_pseudo": 150}, "refine_passes": 1,
    "select_tol": 0.003, "top_k_robust": 12, "n_subsets": 20, "subset_frac": 0.5, "cache_entries": 900,
    "text_score": None, "text_blend": None, "rescue_primary_checks": 12,
    "eo": {"freeze_scores": True, "search_keys": ["snap_cov", "snap_min_iou", "snap_dil", "snap_other", "snap_span",
                                                    "off_px", "off_rel", "off_mask_px"]},
    "ir": {"force_snap": True, "snap_fallback_loss": 0.001},
    "gate": {"k": [2, 3], "t_det": [0.15, 0.25, 0.35, 0.5], "u_min": [0.90, 0.95, 0.98, 0.995], "tie_tol": 1e-4},
    "rescue": {"z_min": [4.0, 6.0, 8.0, 12.0], "d95n_min": [0.5, 0.75, 1.0, 1.5], "u_min": [0.95, 0.98, 0.99],
               "rank_max": [1, 2, 3], "det_min": [0.0, 0.02, 0.05], "min_nb": 3, "accept": "both"},
    "objective": {"w_gray": 496, "w_pseudo": 200},
    "pseudo_min_modules": 28,
    "variants": {"high_prec": {"max_loss": 0.02, "gate": False, "rescue": False},
                 "cliff_safe": {"max_loss": 0.02, "gate": True, "rescue": True, "t_anom_span": 0.4,
                                "t_anom_step": 0.02}},
}


def s5() -> dict:
    """configs/v2.yaml `stage5` deep-merged over S5_DEFAULTS."""
    return V.deep_merge(S5_DEFAULTS, V.cfg().get("stage5") or {})


def objective_weights() -> tuple:
    o = s5()["objective"]
    return float(o["w_gray"]), float(o["w_pseudo"])


# ----------------------------------------------------------------------------- units
def uid_of(key: str, view: str = "orig") -> str:
    if view == "orig":
        return key
    if view == "agc":
        return key + AGC_TAG
    raise ValueError(f"view must be one of {V.VIEWS}, got {view!r}")


def parse_uid(uid) -> tuple:
    """uid ("key" | "key#agc") or (key, view) tuple -> (key, view)."""
    if isinstance(uid, tuple):
        key, view = uid
        if view not in V.VIEWS:
            raise ValueError(f"view must be one of {V.VIEWS}, got {view!r}")
        return key, view
    if uid.endswith(AGC_TAG):
        return uid[: -len(AGC_TAG)], "agc"
    return uid, "orig"


def stem_of(uid) -> str:
    return C.parse_key(parse_uid(uid)[0])[2]


def units_for(split: str, stems) -> dict:
    """{uid: domain} of the evaluated image views. train: EO key, IR key (IR_gray) and IR key#agc (IR_pseudo) per
    stem - train IR has no pseudo-colour image, so no palette lookup is needed; test: EO key and IR key with its
    palette domain (V.domain_of)."""
    if split not in C.SPLIT_NAMES:
        raise ValueError(f"split must be one of {C.SPLIT_NAMES}, got {split!r}")
    out = {}
    for s in stems:
        out[C.key_of(split, "EO", s)] = "EO"
        k = C.key_of(split, "IR", s)
        if split == "train":
            out[k] = "IR_gray"
            out[uid_of(k, "agc")] = "IR_pseudo"
        else:
            out[k] = V.domain_of(k, "orig")
    return out


def unit_domain(uid) -> str:
    """Domain of one unit: EO key -> EO; view agc -> IR_pseudo; train IR (view orig) -> IR_gray (train IR has no
    pseudo-colour image); test IR -> its palette domain (V.domain_of)."""
    key, view = parse_uid(uid)
    split, mod, _ = C.parse_key(key)
    if mod == "EO":
        return "EO"
    if view == "agc":
        return "IR_pseudo"
    return "IR_gray" if split == "train" else V.domain_of(key, "orig")


def as_units(keys) -> dict:
    """{uid: domain} from a units dict (returned as is), or from an iterable of keys / uids / (key, view) tuples
    (domains from unit_domain) - the v1 `Evaluator(keys, ...)` calling convention."""
    if isinstance(keys, dict):
        return dict(keys)
    out = {}
    for k in keys:
        u = uid_of(*k) if isinstance(k, tuple) else str(k)
        out[u] = unit_domain(u)
    return out


def run_stems(split: str) -> list:
    """Stems Stage 5 evaluates: train = the validation stems of the run's strict folds (SMOKE: the smoke lists),
    test = V.test_stems()."""
    if split == "train":
        return sorted(set().union(*(set(V.fold_lists(f)[1]) for f in V.run_folds())))
    return list(V.test_stems())


# ----------------------------------------------------------------------------- tables
ID3 = ["key", "view", "cand_id"]
CLS_WANT = ("p_anom", "p_anom_convnext", "p_anom_swin", "p_vis", "p_tab", "p_anom_cal", "p_vis_cal", "p_tab_cal",
            "n_modules", "tv_mode", "tv_n_set", "low_res_flag", "geo_hot_area_frac")
CLS_PREFIX = ("v3_", "g3_", "u3", "u_v2", "v2_")          # thermal_v3 features / levels / legacy columns
RSN_REN = {"reason": "rsn_reason", "cause_probs": "rsn_cause_probs", "exp_score": "rsn_exp",
           "argmax_cause": "rsn_argmax", "reason_src": "rsn_src"}
RSN_KEEP = ("vlm_src", "xm_e", "xm_e_mod", "pair_eo_crack_p", "filled")


def table_paths(split: str) -> dict:
    which = "oof" if split == "train" else "test"
    return {"cand": V.tbl(which, "candidates"), "cls": V.tbl(which, "crop_cls_probs"),
            "rsn": V.tbl(which, "reason_mbr")}


def _need(df, cols, path):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise KeyError(f"{path}: columns {miss} missing (contract SCHEMAS_V2.md; produced by {V.producer_of(path)})")


def merge_tables(cand, cls=None, rsn=None, info: dict | None = None):
    """candidates ⟕ crop_cls_probs(source == 'cand') ⟕ reason_mbr(source == 'cand', cand_id >= 0) on
    (key, view, cand_id). Stage-3 `cause_probs` becomes `cls_cause_probs`; Stage-4 columns are renamed rsn_*
    (reason_src -> rsn_src). Rows of filled polygons without a candidate (fill_id >= 0, cand_id = -1) are not
    candidates and are left to s5v2_submit's ReasonLookup."""
    info = info if info is not None else {}
    n0 = len(cand)
    cand = cand.drop_duplicates(ID3).reset_index(drop=True)
    info["n_cand_dup"] = int(n0 - len(cand))
    if info["n_cand_dup"]:
        raise ValueError(f"candidates table: {info['n_cand_dup']} duplicated (key, view, cand_id) rows - "
                         f"cand_id must be unique within (key, view) (re-run S2_cands)")
    if cls is not None and len(cls):
        c = cls[cls["source"] == "cand"] if "source" in cls.columns else cls
        want = [x for x in c.columns if x in CLS_WANT or x.startswith(CLS_PREFIX) or x == "cause_probs"]
        c = c[ID3 + want].rename(columns={"cause_probs": "cls_cause_probs"})
        n1 = len(c)
        c = c.drop_duplicates(ID3)
        info["n_cls_dup"] = int(n1 - len(c))
        if info["n_cls_dup"]:
            print(f"[s5v2_engine] WARN crop_cls_probs: {info['n_cls_dup']} duplicated (key, view, cand_id) candidate "
                  f"rows - the first one is used", flush=True)
        cand = cand.drop(columns=[x for x in c.columns if x in cand.columns and x not in ID3])
        cand = cand.merge(c, on=ID3, how="left")
    if rsn is not None and len(rsn):
        r = rsn[(rsn["source"] == "cand")] if "source" in rsn.columns else rsn
        r = r[r["cand_id"] >= 0]
        cols = ID3 + [x for x in RSN_REN if x in r.columns] + [x for x in RSN_KEEP if x in r.columns]
        r = r[cols].rename(columns=RSN_REN)
        n1 = len(r)
        r = r.drop_duplicates(ID3, keep="last")           # S5_fill replaces a row, it never adds a second one
        info["n_rsn_dup"] = int(n1 - len(r))
        if info["n_rsn_dup"]:
            print(f"[s5v2_engine] WARN reason_mbr: {info['n_rsn_dup']} duplicated (key, view, cand_id) candidate "
                  f"rows - the last one is used", flush=True)
        cand = cand.drop(columns=[x for x in r.columns if x in cand.columns and x not in ID3])
        cand = cand.merge(r, on=ID3, how="left")
    if len(cand) != n0:
        raise RuntimeError(f"merge_tables changed the number of candidate rows ({n0} -> {len(cand)})")
    return cand


def load_split(split: str, keys=None, workers: int = 0):
    """-> merged DataFrame (candidates ⟕ crop_cls_probs ⟕ reason_mbr on (key, view, cand_id)) restricted to
    `keys`, with every signal column of section 9.2; `df.attrs["info"]` holds the coverage report. Raises
    FileNotFoundError naming the producing step when a table is missing. `workers` is accepted for interface
    compatibility with v1 (nothing is recomputed here: thermal_v3 levels come from the Stage-3 table)."""
    P = table_paths(split)
    cand = V.load_df(P["cand"])
    _need(cand, ID3 + ["mod", "stem", "domain", "poly"], P["cand"])
    cls = V.load_df(P["cls"])
    _need(cls, ID3 + ["source"], P["cls"])
    rsn = V.load_df(P["rsn"])
    _need(rsn, ID3 + ["source", "reason", "cause_probs"], P["rsn"])
    if keys is not None:
        ks = set(keys)
        cand, cls, rsn = cand[cand["key"].isin(ks)], cls[cls["key"].isin(ks)], rsn[rsn["key"].isin(ks)]
    bad = sorted(set(cand["domain"].dropna().unique()) - set(DOMAINS))
    if bad or cand["domain"].isna().any():
        raise ValueError(f"{P['cand']}: unexpected `domain` values {bad or 'NaN'} (expected {DOMAINS})")
    bad = sorted(set(cand["view"].unique()) - set(V.VIEWS))
    if bad:
        raise ValueError(f"{P['cand']}: unexpected `view` values {bad} (expected {V.VIEWS})")
    info = {"split": split, "candidates": str(P["cand"]), "n_cand": int(len(cand)),
            "n_cls_rows": int(len(cls)), "n_rsn_rows": int(len(rsn))}
    df = merge_tables(cand, cls, rsn, info)
    per = {}
    for d in DOMAINS:
        g = df[df["domain"] == d]
        e = {"n_cand": int(len(g)), "n_images": int(g[["key", "view"]].drop_duplicates().shape[0])}
        for col in dict.fromkeys(D.SIGNALS + ("p_anom", "rsn_reason", "poly", "poly_mean", "poly_er")):
            e[f"cover_{col}"] = (float(g[col].notna().mean()) if (col in g.columns and len(g)) else 0.0)
        per[d] = e
    info["domains"] = per
    info["has_gt_cols"] = bool({"gt_iou", "gt_label"} <= set(df.columns))
    df.attrs["info"] = info
    return df


def cands_by_uid(df) -> dict:
    """{uid: s5v2_decide.Cands2} (parsed once). The domain of a unit is the `domain` column of its rows. EO train
    rows carry their v1 fold (`fold` column, fold_src v1) for the cross-fitted v1 'learned' scorers, if used."""
    out = {}
    has_fold = "fold" in df.columns
    for (key, view), g in df.groupby(["key", "view"], sort=True):
        doms = g["domain"].unique()
        if len(doms) != 1:
            raise ValueError(f"candidates of ({key}, {view}) carry several domains {list(doms)}")
        c = D.prepare_candidates(g, str(doms[0]))
        if has_fold and str(doms[0]) == "EO":
            f = g["fold"].iloc[0]
            c.fold = int(f) if f is not None and np.isfinite(f) else -1
        out[uid_of(key, view)] = c
    return out


cands_by_key = cands_by_uid                      # v1 name (a view-orig uid IS the key)


def n_modules_train(units: dict, gt: dict) -> dict:
    """{uid: n_modules} of the IR units of train = number of IR GT objects of the image (section 7.2: the same
    number for both views, equal to agc_info.n_modules)."""
    return {u: len(gt.get(parse_uid(u)[0], ())) for u, d in units.items() if d != "EO"}


def n_modules_test(units: dict, df) -> dict:
    """{uid: n_modules} of the IR test units: the image-level `n_modules` of the Stage-3 table (size of the
    image's base set); -1 when the image has no classifier row."""
    out = {u: -1 for u, d in units.items() if d != "EO"}
    if "n_modules" in df.columns:
        g = df[df["mod"] == "IR"].dropna(subset=["n_modules"]).groupby(["key", "view"])["n_modules"].first()
        for (key, view), v in g.items():
            u = uid_of(key, view)
            if u in out:
                out[u] = int(v)
    return out


# ----------------------------------------------------------------------------- text settings
def text_settings() -> dict:
    """What the F1_TEXT truths and the MBR fallbacks of decide() use: lam / cause weights / pool of the v2 Stage-4
    fit (checkpoints/vlm_reason_v2/mbr_params.json), sub-draw settings of configs stage4.mbr (v1 defaults 0.5 /
    20), and the objective text variant (stage5.text_score, else Stage 4's criterion: mean_f1 -> mean3,
    min_raw -> min3)."""
    cfg = s5()
    m4 = (V.cfg().get("stage4") or {}).get("mbr") or {}
    out = {"lam": None, "cause_weights": None, "pool": str(m4.get("pool", "all")),
           "criterion": m4.get("criterion"), "sub_frac": float(m4.get("sub_frac", 0.5)),
           "sub_draws": int(m4.get("sub_draws", 20)), "source": "configs", "vlm_oof_leaky": None}
    p = V.CKPT / "vlm_reason_v2" / "mbr_params.json"
    if p.exists():
        d = V.read_json(p)
        lam = d.get("lam")
        out.update(lam=None if lam is None else float(lam), cause_weights=d.get("cause_weights") or None,
                   pool=str(d.get("pool", out["pool"])), criterion=d.get("criterion", out["criterion"]),
                   source=str(p), vlm_oof_leaky=d.get("vlm_oof_leaky"))
    if out["pool"] not in ("all", "train"):
        out["pool"] = "all"
    if out["vlm_oof_leaky"] is None:
        out["vlm_oof_leaky"] = ((V.cfg().get("stage4") or {}).get("vlm") or {}).get("mode", "reuse_v1") == "reuse_v1"
    v = cfg.get("text_score") or ("min3" if out["criterion"] == "min_raw" else "mean3")
    if v not in VARIANTS:
        raise ValueError(f"stage5.text_score must be one of {VARIANTS}, got {v!r}")
    out["variant"] = v
    lam_t = cfg.get("text_blend")
    out["text_lam"] = float(lam_t if lam_t is not None else (out["lam"] if out["lam"] is not None else 0.5))
    return out


# ----------------------------------------------------------------------------- results / objective
@dataclass
class DomResult(E1.ModResult):
    """v1 ModResult of one DOMAIN (`mod` holds the domain name, `keys` the uids) + the array-image flags."""
    array: np.ndarray | None = None     # bool per image: counts for the array-only TIoU of IR_pseudo (else all True)

    def __post_init__(self):
        if self.array is None:
            self.array = np.ones(len(self.keys), dtype=bool)

    @property
    def domain(self) -> str:
        return self.mod

    def take(self, idx) -> "DomResult":
        idx = np.asarray(idx, dtype=np.int64)
        return DomResult(self.mod, [self.keys[i] for i in idx], self.stats[idx].copy(), self.tsum[idx].copy(),
                         self.tcnt[idx].copy(), self.gcnt[idx].copy(), tuple(self.tnames), self.array[idx].copy())

    def copy(self) -> "DomResult":
        return self.take(np.arange(len(self.keys)))

    def array_keys(self) -> set:
        return {k for k, a in zip(self.keys, self.array) if a}


def objective(res: dict, variant: str, cause_ids, keyset=None, weights=None) -> dict:
    """res = {domain: DomResult} (full results, NOT array-filtered).
    A = 0.7 F1_TIoU + 0.3 F1_TEXT over EO + IR_gray.
    B = 0.7 F1_TIoU(EO + IR_pseudo ARRAY images) + 0.3 F1_TEXT(EO + ALL IR_pseudo images).
    B_all = the same with TIoU on all IR_pseudo images (report only).
    mix = (w_gray A + w_pseudo B) / (w_gray + w_pseudo); the two IR views are never summed into one score.
    `*_g` = the value minus 1 when a cause with GT has no matched GT (v1 text guard; for B it is evaluated on EO +
    ALL IR_pseudo images). `keyset` (uids) restricts every term to a subset of the images (subset bootstraps).
    A domain without result is left out; B is None without IR_pseudo, A is None without EO and IR_gray."""
    eo, gray, ps = res.get("EO"), res.get("IR_gray"), res.get("IR_pseudo")
    wg, wp = objective_weights() if weights is None else (float(weights[0]), float(weights[1]))

    def summ(parts, ks):
        return E1.summarize({k: v for k, v in parts.items() if v is not None}, ks, variant, cause_ids)

    out = {"variant": variant, "A": None, "B": None, "B_all": None, "A_g": None, "B_g": None,
           "guard_A": None, "guard_B": None, "sum_A": None, "sum_B_text": None, "sum_B_array": None}
    if eo is not None or gray is not None:
        sA = summ({"EO": eo, "IR_gray": gray}, keyset)
        out.update(A=sA["objective"], guard_A=bool(sA["guard_ok"]), sum_A=sA,
                   A_g=sA["objective"] - (0.0 if sA["guard_ok"] else 1.0))
    if ps is not None:
        sT = summ({"EO": eo, "IR_pseudo": ps}, keyset)
        ks = (set(eo.keys) if eo is not None else set()) | ps.array_keys()
        if keyset is not None:
            ks &= set(keyset)
        sL = summ({"EO": eo, "IR_pseudo": ps}, ks)
        B = 0.7 * sL["F1_TIoU"] + 0.3 * sT["F1_TEXT"]
        out.update(B=B, B_all=sT["objective"], guard_B=bool(sT["guard_ok"]), sum_B_text=sT, sum_B_array=sL,
                   B_g=B - (0.0 if sT["guard_ok"] else 1.0))
    if out["A"] is not None and out["B"] is not None and (wg + wp) > 0:
        out["mix"] = (wg * out["A"] + wp * out["B"]) / (wg + wp)
        out["mix_g"] = (wg * out["A_g"] + wp * out["B_g"]) / (wg + wp)
    else:
        one = "A" if out["A"] is not None else "B"
        out["mix"], out["mix_g"] = out[one], out[one + "_g"]
    return out


def compact_objective(o: dict) -> dict:
    """JSON-friendly digest of objective()."""
    r6 = lambda x: None if x is None else round(float(x), 6)  # noqa: E731
    out = {k: r6(o.get(k)) for k in ("A", "B", "B_all", "mix", "A_g", "B_g", "mix_g")}
    out.update(guard_A=o.get("guard_A"), guard_B=o.get("guard_B"), variant=o.get("variant"))
    for name in ("sum_A", "sum_B_text", "sum_B_array"):
        if o.get(name) is not None:
            out[name] = E1.compact(o[name])
    return out


def subset_stats(res: dict, which: str, variant: str, cause_ids, n_sub: int, frac: float, seed: int,
                 group_of: dict | None = None, weights=None) -> dict:
    """objective()[which] (which in A | B | mix, raw value) on n_sub random subsets (Public/Private-like). The
    sampling unit is the group of an image: `group_of` maps stem -> group (the strict-fold scene segment, so
    near-duplicate frames and both modalities / views of a stem stay together); default: the stem itself."""
    group_of = group_of or {}
    by_group: dict = {}
    for r in res.values():
        for u in r.keys:
            s = stem_of(u)
            by_group.setdefault(group_of.get(s, s), set()).add(u)
    groups = sorted(by_group)
    if not groups:
        return {"mean": None, "p10": None, "min": None, "std": None, "values": []}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_sub)):
        sel = rng.choice(len(groups), size=max(1, int(round(frac * len(groups)))), replace=False)
        ks = set().union(*(by_group[groups[i]] for i in sel))
        v = objective(res, variant, cause_ids, ks, weights)[which]
        vals.append(0.0 if v is None else float(v))
    v = np.array(vals)
    return {"mean": float(v.mean()), "p10": float(np.percentile(v, 10)), "min": float(v.min()),
            "std": float(v.std()), "values": [round(float(x), 5) for x in v]}


def fastscore_objective(preds: dict, gt: dict, sent_score, res_or_units: dict, array_uids, stats: dict | None = None,
                        keyset=None) -> dict:
    """Independent re-score with v1 fastscore (official semantics): preds / gt keyed by uid, `res_or_units` =
    {uid: domain}; -> {"A", "B", "B_all"} (None when the domain is absent). `stats`: precomputed
    fastscore.all_image_stats (optional, reused across text variants)."""
    units = res_or_units
    if keyset is not None:
        units = {u: d for u, d in units.items() if u in keyset}
    by = {d: sorted(u for u, dd in units.items() if dd == d) for d in DOMAINS}
    gt_u = {u: gt.get(u, []) for u in units}
    pr_u = {u: preds.get(u, []) for u in units}
    if stats is None:
        stats = fastscore.all_image_stats(pr_u, gt_u, sorted(units))

    def score(tiou_keys, text_keys):
        loc = fastscore.aggregate(stats, tiou_keys)
        txt = fastscore.f1_text(pr_u, gt_u, sent_score, keys=text_keys)
        return 0.7 * loc["F1_TIoU"] + 0.3 * txt["F1_TEXT"]

    out = {"A": None, "B": None, "B_all": None}
    if by["EO"] or by["IR_gray"]:
        ka = by["EO"] + by["IR_gray"]
        out["A"] = score(ka, ka)
    if by["IR_pseudo"]:
        arr = [u for u in by["IR_pseudo"] if u in array_uids]
        out["B"] = score(by["EO"] + arr, by["EO"] + by["IR_pseudo"])
        out["B_all"] = score(by["EO"] + by["IR_pseudo"], by["EO"] + by["IR_pseudo"])
    return out


# ----------------------------------------------------------------------------- workers
# Workers are started with the 'spawn' method (never fork after OpenCV use, rule R5); each imports this module
# (hence v2common: strict folds + write guard) and receives only its own shard once, at start-up.
_G: dict = {}            # per-process worker data (shard only)


def _mask_info(cache: dict, uid: str):
    key = parse_uid(uid)[0]                               # the two views of an image share the mask
    m = cache.get(key)
    if m is None:
        arr = (_G.get("masks") or {}).get(key)
        if arr is None:
            split, mod, stem = C.parse_key(key)
            arr = V.load_mask(split, mod, stem)
        m = cache[key] = D1.MaskInfo(arr)
    return m


def _cands(uid: str, domain: str):
    c = _G["cands"].get(uid)
    return c if c is not None else D.prepare_candidates(None, domain)


RESCUE_SHORTCUT = True   # reuse the rescue-off result of an image no candidate of which can be rescued (exact)
BASE_KEEP = 3            # rescue-off result sets kept per worker (one per parameter set that differs elsewhere)
_RESCUE_ONLY = D.RESCUE_KEYS + ("rescue", "r_min_nb")


def _base_store(p: dict) -> dict:
    """Per-worker store {uid: result} of the rescue-OFF evaluation of the parameter set `p` (resolved) belongs to."""
    import json
    sig = json.dumps({k: v for k, v in p.items() if k not in _RESCUE_ONLY}, sort_keys=True, default=float)
    stores = _G.setdefault("base", OrderedDict())
    st = stores.get(sig)
    if st is None:
        st = stores[sig] = {}
        while len(stores) > BASE_KEEP:
            stores.popitem(last=False)
    else:
        stores.move_to_end(sig)
    return st


def _eval_domain(params: dict, domain: str, uids: list, masks: dict) -> dict:
    """{uid: (stats, tsum, tcnt)}. IR domains: with the rescue on, an image without any candidate that passes the
    static rescue conditions (s5v2_decide.rescue_static) is identical to its rescue-off evaluation, which is
    computed once per worker and reused across the rescue grid (432 points per IR domain)."""
    if domain == "EO" or not RESCUE_SHORTCUT:
        return {u: _eval_uid(u, domain, params, _mask_info(masks, u)) for u in uids}
    p = D.resolve_params(params, domain)
    store = _base_store(p)
    out = {}
    if not p["rescue"]:
        for u in uids:
            out[u] = store[u] = _eval_uid(u, domain, params, _mask_info(masks, u))
        return out
    params_off = None
    for u in uids:
        cd = _cands(u, domain)
        if len(cd) and D.rescue_static(cd, p).any():
            out[u] = _eval_uid(u, domain, params, _mask_info(masks, u))
            continue
        r = store.get(u)
        if r is None:
            if params_off is None:
                params_off = dict(params)
                params_off[domain] = {**(params.get(domain) or {}), "rescue": False}
            r = store[u] = _eval_uid(u, domain, params_off, _mask_info(masks, u))
        out[u] = r
    return out


def _eval_uid(uid, domain, params, minfo):
    objs = D.decide(_cands(uid, domain), minfo, params, domain)
    g = _G["gt"].get(uid, [])
    st = fastscore.image_stats(objs, g)
    stats = np.array([st[c] for c in CLASSES], dtype=np.float64)
    tsum, tcnt = E1.image_text_entries(objs, g, _G["tabs"], _G["cause_idx"])
    return stats, tsum, tcnt


def _handle(cmd, payload, my: dict, masks: dict):
    if cmd == "eval":
        params, domain = payload
        return _eval_domain(params, domain, my[domain], masks)
    if cmd == "predict":
        params, domains = payload
        out = {}
        for d in domains:
            for u in my[d]:
                objs, meta = D.decide(_cands(u, d), _mask_info(masks, u), params, d, return_meta=True)
                key, view = parse_uid(u)
                for m in meta:
                    m["view"], m["domain"] = view, d
                out[u] = (objs, meta)
        return out
    if cmd == "ping":
        return {}
    raise ValueError(cmd)


def _worker_loop(conn, init: dict):
    import cv2
    cv2.setNumThreads(1)
    V.bootstrap()
    global _G
    _G = init
    my = {d: [u for u in init["uids"] if init["units"][u] == d] for d in DOMAINS}
    masks: dict = {}
    while True:
        try:
            cmd, payload = conn.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd == "stop":
            break
        try:
            conn.send(("ok", _handle(cmd, payload, my, masks)))
        except Exception:                                 # reported to the parent, which raises RuntimeError
            conn.send(("err", traceback.format_exc()))
    conn.close()


class Evaluator:
    """Persistent sharded worker pool over a fixed set of image views (fork of the v1 Evaluator; result cache key =
    domain | params_signature(params, domain)). gt=None for test (predict only).

    keys       {uid: domain} (units_for), or - the v1 calling convention - an iterable of keys / uids / (key, view)
               tuples whose domains follow from unit_domain (test IR keys: palette domain)
    cands      {uid: Cands2} (cands_by_uid) or the merged DataFrame of load_split (parsed here); units without
               candidates are evaluated with an empty candidate set
    gt         {key: [objects with 'cause']} - shared by both views of a key
    tabs       text lookup tables (v1 build_text_tables); cause_ids: bank cluster ids
    n_modules  {uid: int} of the IR units; array_min: IR_pseudo units with n_modules >= array_min are the 'array'
               images of the B objective (None: every IR_pseudo unit counts)
    masks      optional {key: bool HxW} (unit tests); default: V.load_mask of the key, loaded lazily per worker
    """

    def __init__(self, keys, cands, gt: dict | None = None, tabs: dict | None = None,
                 cause_ids: list | None = None, workers: int = 1, cache_entries: int = 600,
                 n_modules: dict | None = None, array_min: int | None = None, masks: dict | None = None):
        units = as_units(keys)
        if not isinstance(cands, dict):              # the merged table of load_split
            if not hasattr(cands, "groupby"):
                raise TypeError(f"Evaluator: cands must be a {{uid: Cands2}} dict or the load_split DataFrame, got "
                                f"{type(cands).__name__}")
            cands = cands_by_uid(cands)
        stray = sorted(set(cands) - set(units))
        if stray:
            cands = {u: c for u, c in cands.items() if u in units}
        bad = sorted({d for d in units.values() if d not in DOMAINS})
        if bad:
            raise ValueError(f"Evaluator: unknown domains {bad} (expected {DOMAINS})")
        self.units = {u: units[u] for u in sorted(units)}
        wrong = [u for u, c in cands.items() if c.domain != self.units[u]]
        if wrong:
            raise ValueError(f"Evaluator: {len(wrong)} units whose candidates carry another domain than the unit, "
                             f"e.g. {wrong[0]}: table {cands[wrong[0]].domain!r} vs unit {self.units[wrong[0]]!r} "
                             f"(the `domain` column of candidates.parquet must equal V.domain_of(key, view))")
        self.n_stray_cands = len(stray)              # candidate images outside the evaluated units (ignored)
        self.uids = list(self.units)
        self.dom_uids = {d: [u for u in self.uids if self.units[u] == d] for d in DOMAINS}
        self.domains = [d for d in DOMAINS if self.dom_uids[d]]
        self.cause_ids = list(cause_ids or [])
        self.tnames = tuple(tabs) if tabs else BASE_COLS
        cause_idx = {c: i for i, c in enumerate(self.cause_ids)}
        gt = gt or {}
        self.gt = {u: gt[parse_uid(u)[0]] for u in self.uids if parse_uid(u)[0] in gt}     # by uid
        self.gcnt = {u: E1.gt_cause_counts(g, cause_idx) for u, g in self.gt.items()}
        self.array, self.array_info = self._array_flags(n_modules, array_min)
        self.cache: OrderedDict = OrderedDict()
        self.cache_entries = int(cache_entries)
        self.n_evals = {d: 0 for d in DOMAINS}
        self.n_hits = 0
        self.workers = max(1, min(int(workers), len(self.uids) or 1))
        self.procs, self.conns = [], []
        self._local_masks: dict = {}
        self._g = None
        if self.workers <= 1:                        # in-process: _broadcast installs this evaluator's data
            self._g = {"uids": self.uids, "units": self.units, "cands": cands, "gt": self.gt, "tabs": tabs,
                       "cause_idx": cause_idx, "masks": masks}
            return
        shards = [[] for _ in range(self.workers)]
        for d in DOMAINS:                            # LPT balance per domain on candidate + GT counts
            load = np.zeros(self.workers)
            wt = {u: 5 + len(cands.get(u, ())) + len(self.gt.get(u, ())) for u in self.dom_uids[d]}
            for u in sorted(self.dom_uids[d], key=lambda u: -wt[u]):
                w = int(np.argmin(load))
                shards[w].append(u)
                load[w] += wt[u]
        ctx = mp.get_context("spawn")
        env_threads = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"          # inherited by the spawned interpreters
        try:
            for sh in shards:
                keys = {parse_uid(u)[0] for u in sh}
                init = {"uids": sh, "units": {u: self.units[u] for u in sh},
                        "cands": {u: cands[u] for u in sh if u in cands},
                        "gt": {u: self.gt[u] for u in sh if u in self.gt}, "tabs": tabs, "cause_idx": cause_idx,
                        "masks": ({k: masks[k] for k in keys if k in masks} if masks else None)}
                a, b = ctx.Pipe()
                p = ctx.Process(target=_worker_loop, args=(b, init), daemon=True)
                p.start()
                b.close()
                self.procs.append(p)
                self.conns.append(a)
        finally:
            if env_threads is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = env_threads
        self._broadcast("ping", None)

    def _array_flags(self, n_modules, array_min):
        """{uid: bool} for the IR_pseudo units + a report. The array filter is ignored (with a WARN) when it is not
        configured or when the array subset holds no hotspot GT (smoke key sets)."""
        ps = self.dom_uids["IR_pseudo"]
        info = {"array_min": array_min, "n_pseudo": len(ps), "n_array": len(ps), "active": False, "why": None}
        flags = {u: True for u in ps}
        if not ps:
            return flags, info
        if n_modules is None or array_min is None:
            info["why"] = "no n_modules / pseudo_min_modules given: every IR_pseudo image counts"
            return flags, info
        arr = {u: int(n_modules.get(u, -1)) >= int(array_min) for u in ps}
        info["n_array"] = int(sum(arr.values()))
        if self.gt:
            n_hot = sum(o.get("label") == "hotspot" for u in ps if arr[u] for o in self.gt.get(u, ()))
            info["n_array_hotspot_gt"] = int(n_hot)
            if n_hot == 0:
                info["why"] = (f"the array subset (n_modules >= {array_min}: {info['n_array']} of {len(ps)} IR_pseudo "
                               f"images) has no hotspot GT: array_only is ignored")
                print(f"[s5v2_engine] WARN {info['why']}", flush=True)
                info["n_array"] = len(ps)
                return flags, info
        elif info["n_array"] == 0:
            info["why"] = "no IR_pseudo image reaches pseudo_min_modules: array_only is ignored"
            print(f"[s5v2_engine] WARN {info['why']}", flush=True)
            info["n_array"] = len(ps)
            return flags, info
        info["active"] = True
        return arr, info

    # -- plumbing
    def _broadcast(self, cmd, payload) -> dict:
        if self.workers <= 1:
            global _G
            _G = self._g                             # several in-process evaluators may coexist
            return _handle(cmd, payload, {d: list(self.dom_uids[d]) for d in DOMAINS}, self._local_masks)
        for c in self.conns:
            c.send((cmd, payload))
        out, errs = {}, []
        for c, p in zip(self.conns, self.procs):
            while not c.poll(5.0):                   # never hang on a dead worker
                if not p.is_alive():
                    self.close()
                    raise RuntimeError(f"stage5 worker {p.pid} died (exit code {p.exitcode})")
            status, res = c.recv()
            if status == "err":
                errs.append(res)
            else:
                out.update(res)
        if errs:
            raise RuntimeError("stage5 worker failed:\n" + errs[0])
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(("stop", None))
                c.close()
            except (OSError, ValueError):            # the pipe is already closed / the worker is gone
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        self.procs, self.conns = [], []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # -- API
    def array_uids(self) -> set:
        return {u for u, a in self.array.items() if a}

    def eval_domain(self, params: dict, domain: str, array_only: bool = False) -> DomResult:
        """Per-image sufficient statistics of one domain under `params` (cached per resolved domain params).
        array_only (IR_pseudo): only the array images (n_modules >= stage5.pseudo_min_modules)."""
        if domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}, got {domain!r}")
        sig = domain + "|" + D.params_signature(params, domain)
        r = self.cache.get(sig)
        if r is not None:
            self.cache.move_to_end(sig)
            self.n_hits += 1
        else:
            out = self._broadcast("eval", (params, domain))
            us = self.dom_uids[domain]
            K = len(self.cause_ids)
            zero_g = np.zeros(K)
            r = DomResult(domain, list(us),
                          np.stack([out[u][0] for u in us]) if us else np.zeros((0, 3, 4)),
                          np.stack([out[u][1] for u in us]) if us else np.zeros((0, len(self.tnames), K)),
                          np.stack([out[u][2] for u in us]) if us else np.zeros((0, K)),
                          np.stack([self.gcnt.get(u, zero_g) for u in us]) if us else np.zeros((0, K)),
                          self.tnames, np.array([self.array.get(u, True) for u in us], dtype=bool))
            self.cache[sig] = r
            self.n_evals[domain] += 1
            while len(self.cache) > self.cache_entries:
                self.cache.popitem(last=False)
        if array_only:
            return r.take(np.flatnonzero(r.array))
        return r

    def evaluate(self, params: dict, domains=DOMAINS) -> dict:
        """{domain: DomResult} for the domains that have units (full results; objective() applies the array rule)."""
        return {d: self.eval_domain(params, d) for d in domains if self.dom_uids[d]}

    def predict(self, params: dict, domains=DOMAINS) -> dict:
        """{(key, view): (objs, meta)} for every unit of the given domains; each meta dict also carries `view` and
        `domain`."""
        out = self._broadcast("predict", (params, [d for d in domains if self.dom_uids[d]]))
        return {parse_uid(u): v for u, v in out.items()}


def test_evaluator(workers: int | None = None, df=None) -> Evaluator:
    """Evaluator over every test image of the run (predict only): what s5v2_submit uses for step 1 of the plan."""
    stems = run_stems("test")
    units = units_for("test", stems)
    keys = sorted(units)
    if df is None:
        df = load_split("test", keys)
    return Evaluator(units, cands_by_uid(df), None, None, None, int(workers or s5()["workers"]),
                     cache_entries=8, n_modules=n_modules_test(units, df), array_min=int(s5()["pseudo_min_modules"]))


# ----------------------------------------------------------------------------- frames
META_COLS = (("key", "str"), ("view", "str"), ("domain", "str"), ("obj", "int64"), ("label", "str"),
             ("cand_id", "int64"), ("kind", "str"), ("score", "float64"), ("s_panel", "float64"),
             ("s_anom", "float64"), ("reason_src", "str"), ("reason", "str"), ("rescued", "bool"),
             ("v2_r", "float64"), ("v2_rank", "float64"), ("cause_probs", "str"), ("points", "str"),
             ("s_fuse", "float64"), ("n_det", "float64"), ("gate_fire", "bool"), ("u3", "float64"),
             ("v3_zmax", "float64"), ("v3_d95_n", "float64"), ("geom_src", "str"), ("vlm_src", "str"))


def meta_frame_v2(preds: dict, metas: dict):
    """Fork of v1 meta_frame with the v2 columns: one row per emitted object. `preds` / `metas` are keyed by
    (key, view) tuples or by uid strings ("key" = view orig, "key#agc"). Columns (fixed order and dtypes, also when
    empty): META_COLS = the v1 columns (key, obj, label, cand_id, kind, score, s_panel, s_anom, reason_src, reason,
    rescued, v2_r = v3_score, v2_rank = its in-image rank, cause_probs, points) + view, domain, s_fuse, n_det,
    gate_fire, u3, v3_zmax, v3_d95_n, geom_src, vlm_src. EO rows: s_fuse / n_det / u3 / v3_* are NaN, gate_fire
    False."""
    import json

    import pandas as pd
    rows = []
    for k in sorted(preds, key=lambda k: parse_uid(k)):
        key, view = parse_uid(k)
        ms = metas.get(k, [])
        if len(ms) != len(preds[k]):
            raise ValueError(f"meta_frame_v2: {len(preds[k])} objects but {len(ms)} meta rows for {k!r}")
        for j, (o, m) in enumerate(zip(preds[k], ms)):
            dom = m.get("domain")
            if dom is None:
                dom = "EO" if C.parse_key(key)[1] == "EO" else V.domain_of(key, view)
            rows.append({
                "key": key, "view": view, "domain": dom, "obj": j, "label": o["label"],
                "cand_id": int(m.get("cand_id", -1)), "kind": m.get("kind"), "score": m.get("score"),
                "s_panel": m.get("s_panel"), "s_anom": m.get("s_anom"), "reason_src": m.get("reason_src"),
                "reason": o.get("reason"), "rescued": bool(m.get("rescued", False)), "v2_r": m.get("v2_r"),
                "v2_rank": m.get("v2_rank"),
                "cause_probs": json.dumps(m["cause_probs"], ensure_ascii=False) if m.get("cause_probs") else None,
                "points": json.dumps(o["points"]), "s_fuse": m.get("s_fuse"), "n_det": m.get("n_det"),
                "gate_fire": bool(m.get("gate_fire", False)), "u3": m.get("u3"), "v3_zmax": m.get("v3_zmax"),
                "v3_d95_n": m.get("v3_d95_n"), "geom_src": m.get("geom_src"), "vlm_src": m.get("vlm_src")})
    df = pd.DataFrame(rows, columns=[c for c, _ in META_COLS])
    for c, t in META_COLS:
        if t == "str":
            df[c] = df[c].astype(object).where(df[c].notna(), None)
        elif t == "float64":
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        else:
            df[c] = df[c].astype(t)
    return df


def image_stats_frame_v2(res: dict, cids: list, variant: str):
    """Fork of v1 stage5_search.image_stats_frame keyed by (key, view): per-image sufficient statistics (TIoU sums
    per class, matched anomaly GT / text sums per cause under `variant`) + domain, array flag, strict fold, scene
    segment and group -> oof/stage5_image_stats_{name}.parquet."""
    import pandas as pd
    try:
        fo, seg = V.fold_of(), V.segment_of()
    except FileNotFoundError:                             # no strict folds (unit tests): columns stay -1 / None
        fo, seg = {}, {}
    try:
        grp = C.groups()
    except FileNotFoundError:
        grp = {}
    rows = []
    for d, r in res.items():
        T = r.text_sums(variant)
        for i, u in enumerate(r.keys):
            key, view = parse_uid(u)
            _, mod, stem = C.parse_key(key)
            row = {"key": key, "view": view, "domain": d, "mod": mod, "stem": stem, "fold": int(fo.get(stem, -1)),
                   "segment": seg.get(stem), "group": grp.get(stem), "array": bool(r.array[i])}
            for ci, c in enumerate(fastscore.CLASSES):
                row.update({f"sr_{c}": float(r.stats[i, ci, 0]), f"ng_{c}": int(r.stats[i, ci, 1]),
                            f"ss_{c}": float(r.stats[i, ci, 2]), f"np_{c}": int(r.stats[i, ci, 3])})
            for ci, c in enumerate(cids):
                row[f"gt_{c}"] = int(r.gcnt[i, ci])
                row[f"matched_{c}"] = int(r.tcnt[i, ci])
                row[f"tsum_{c}"] = float(T[i, ci])
            rows.append(row)
    return pd.DataFrame(rows)
