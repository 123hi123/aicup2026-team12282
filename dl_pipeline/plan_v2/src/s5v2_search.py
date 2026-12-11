# -*- coding: utf-8 -*-
"""Stage 5a of plan_v2 (SCHEMAS_V2.md section 9.5): three-domain OOF calibration of the decision function.

    python src/s5v2_search.py --workers 20                       # all steps (resumable)
    python src/s5v2_search.py --steps variants,final --force
    AICUP_SMOKE=1 AICUP_PLAN=~/aicup/plan_v2_smoke python src/s5v2_search.py --workers 8      # smoke

Objectives (s5v2_engine.objective; exact fastscore semantics, verified in the final step):
  A   = 0.7 F1_TIoU + 0.3 F1_TEXT over EO + IR_gray (train IR, view orig)
  B   = 0.7 F1_TIoU(EO + IR_pseudo ARRAY images) + 0.3 F1_TEXT(EO + ALL IR_pseudo images)   (train IR, view agc)
  mix = (w_gray A + w_pseudo B) / (w_gray + w_pseudo)                                         (report)
Block objective: EO and IR_gray blocks maximise A, IR_pseudo blocks maximise B; a block changes only
params[domain]. A parameter set with a cause cluster unmatched in OOF gets objective - 1 (v1 text guard).

Steps (each resumable; state in cache/scratch/stage5/, Optuna study in cache/scratch/stage5/optuna.db):
  search    TPE (optuna, seeded, multivariate) in blocks r{round}_{domain}; random search fallback.
            EO: score / threshold / dedupe / recover parameters are FROZEN to the inherited v1 values and geom_src
            is fixed by consensus_EO.json (stage5.eo.freeze_scores); only stage5.eo.search_keys are searched.
            IR: geom_src within consensus_IR.json geom_allowed; snap forced on (stage5.ir.force_snap).
  refine    coordinate descent per domain around the best point.
  select    per domain: among the top-k parameter sets within select_tol of the best, the best subset p10 (random
            halves of the strict-fold scene segments); then the IR "snap off" fallback (stage5.ir.snap_fallback_loss).
  gate      anti-veto gate grid per IR domain; ties within gate.tie_tol -> the STRICTEST point; the gate stays on
            unless it lowers the domain objective by more than select_tol.
  rescue    dual-condition rescue grid per IR domain; primary keeps it only if objective AND subset p10 improve.
  ablate    per domain: no gate, no rescue, snap off, geom_src mean / consensus / edge, detector-only,
            classifier-only, no thermal level, and the v1 step ablations.
  variants  high_prec (raise t_anom for precision, gate and rescue off) and cliff_safe (gate on, best-recall rescue
            point, lower t_anom) per IR domain within the loss budgets.
  final     configs/stage5_v2_{,high_prec_,cliff_safe_}params.json, oof/stage5_{pred,pred_meta,image_stats}_*,
            diagnostics/stage5_v2_search.json; raises if the engine and fastscore differ by > 1e-9 on A or B.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import re
import sys
import time
import warnings

import numpy as np

import v2common as V

_PATH0 = list(sys.path)
import fastscore  # noqa: E402  (v1 modules, read-only; imported AFTER v2common - rule R2)
import reasonbank as rb  # noqa: E402
import stage5_search as S1  # noqa: E402  (only `Spec`; its import prepends plan_v1/src to sys.path)

sys.path[:] = _PATH0                                      # keep plan_v2/src first (v2common order)

import s5v2_decide as D  # noqa: E402
import s5v2_engine as E  # noqa: E402

C = V.C
Spec = S1.Spec

STEPS = ("search", "refine", "select", "gate", "rescue", "ablate", "variants", "final")
MUTATING = ("search", "refine", "select", "gate", "rescue", "variants")   # re-running one invalidates later steps
STATE_VERSION = 20                    # bump when the decision function / state layout changes (resets the search)
S5DIR = V.SCRATCH / "stage5"
STATE_PATH = S5DIR / "search_state.json"
EVALS_PATH = S5DIR / "evals.jsonl"
STUDY_DB = S5DIR / "optuna.db"
SEARCH_JSON = V.DIAG / "stage5_v2_search.json"
PARAM_FILES = {"primary": V.CONFIGS / "stage5_v2_params.json",
               "high_prec": V.CONFIGS / "stage5_v2_high_prec_params.json",
               "cliff_safe": V.CONFIGS / "stage5_v2_cliff_safe_params.json"}
VARIANT_NAMES = tuple(PARAM_FILES)
BLOCK_OBJ = {"EO": "A", "IR_gray": "A", "IR_pseudo": "B"}
IR_DOMAINS = ("IR_gray", "IR_pseudo")
V1_GLOBAL_KEYS = ("reason_mode", "mbr_pool", "mbr_blend", "mbr_cause_weights")   # frozen into params["EO"]


# ----------------------------------------------------------------------------- search space
def ir_space(geom_allowed, geom_default: str, have: dict, force_snap: bool) -> list:
    """Search space of one IR domain. `have`: {signal column: bool} - a fusion weight is searched only when its
    signal exists in the OOF table."""
    sp = []
    if len(geom_allowed) > 1:
        ch = [geom_default] + [g for g in geom_allowed if g != geom_default]
        sp.append(Spec("geom_src", "c", choices=tuple(ch)))
    sp += [Spec(w, "f") for w, s in D.FUSE if have.get(s, False)]
    sp += [Spec("w_panel_seg", "f"), Spec("w_panel_obb", "f"), Spec("w_vote", "f"), Spec("w_max_panel", "f")]
    if have.get("f_panel_obbg", False):
        sp.append(Spec("w_panel_obbg", "f"))
    sp += [Spec("t_keep", "f", 0.02, 0.7, 0.01, line=True), Spec("t_mask", "f", 0.0, 0.9, 0.05, line=True),
           Spec("t_nms", "f", 0.3, 0.8, 0.05), Spec("t_contain", "f", 0.5, 0.95, 0.05),
           Spec("t_union", "f", 0.6, 1.0, 0.05)]
    if not force_snap:
        sp.append(Spec("snap", "c", choices=(True, False)))
    sp += [Spec("snap_cov", "f", 0.6, 0.98, 0.02), Spec("snap_min_iou", "f", 0.5, 0.9, 0.05),
           Spec("snap_span", "c", choices=(0.95, 0.90, 0.98)), Spec("snap_dil", "c", choices=(2.0, 1.0, 3.0, 4.0)),
           Spec("snap_other", "c", choices=(0.03, 0.01, 0.06)),
           Spec("recover", "c", choices=(True, False)), Spec("rec_cov", "f", 0.8, 0.99, 0.01),
           Spec("rec_min_area_rel", "f", 0.2, 1.0, 0.05, line=True), Spec("rec_fill", "f", 0.4, 0.85, 0.05),
           Spec("rec_split", "c", choices=(False, True)),
           Spec("off_px", "f", -0.5, 2.5, 0.1, line=True), Spec("off_rel", "f", 0.0, 0.03, 0.0025),
           Spec("off_mask_px", "f", -0.5, 2.0, 0.1, line=True),
           Spec("t_anom", "f", 0.05, 0.95, 0.01, line=True), Spec("t_excl", "f", 0.1, 0.6, 0.05)]
    return sp


def eo_space(freeze: bool, search_keys, have_cls: bool, have_cls_arch: bool) -> list:
    """EO space: the v1 space + the v2 snap parameters; with freeze_scores only `stage5.eo.search_keys`."""
    sp = [s for s in S1.space("EO", have_cls, False, have_cls_arch)]
    sp += [Spec("snap_span", "c", choices=(0.95, 0.90, 0.98)), Spec("snap_dil", "c", choices=(3.0, 1.0, 2.0, 4.0)),
           Spec("snap_other", "c", choices=(0.03, 0.01, 0.06))]
    if not freeze:
        return sp
    names = {s.name for s in sp}
    unknown = [k for k in search_keys if k not in names]
    if unknown:
        raise ValueError(f"stage5.eo.search_keys: unknown parameters {unknown} (searchable: {sorted(names)})")
    return [s for s in sp if s.name in set(search_keys)]


def snap_value(spec: Spec, v):
    """Spec.snap that also maps a float onto the nearest categorical choice (snap_dil 2.0 vs 2, ...)."""
    if spec.kind != "c":
        return spec.snap(v)
    if v in spec.choices:
        return spec.choices[spec.choices.index(v)]
    if isinstance(v, (int, float)) and not isinstance(v, bool) and all(
            isinstance(c, (int, float)) and not isinstance(c, bool) for c in spec.choices):
        return min(spec.choices, key=lambda c: abs(float(c) - float(v)))
    return spec.choices[0]


# ----------------------------------------------------------------------------- pure selection rules
def pick_gate(rows: list, tie_tol: float) -> dict:
    """Gate grid tie rule (section 9.5): among the rows within `tie_tol` of the best objective take the STRICTEST
    point: largest g_k, then largest g_u, then largest g_t_det. rows: [{g_k, g_t_det, g_u, objective}, ...]."""
    if not rows:
        raise ValueError("pick_gate: empty grid")
    best = max(r["objective"] for r in rows)
    near = [r for r in rows if r["objective"] >= best - float(tie_tol)]
    return max(near, key=lambda r: (r["g_k"], r["g_u"], r["g_t_det"]))


def _rescue_strict(r: dict) -> tuple:
    return (r["r_z"], r["r_d95n"], r["r_u"], -r["r_rank"], r["r_det"])


def rank_rescue_cliff(rows: list, floor: float) -> list:
    """Rescue grid rows whose objective stays >= `floor` (guard ok), best recall first (ties: more matched hotspot
    GT, higher recall, higher objective, then the stricter rule)."""
    feas = [r for r in rows if r["guard_ok"] and r["objective"] >= floor]
    return sorted(feas, key=lambda r: (r["matched"], round(r["recall"], 6), round(r["objective"], 6),
                                       _rescue_strict(r)), reverse=True)


def pick_rescue_cliff(rows: list, floor: float) -> tuple:
    """cliff_safe rescue point: the best-recall grid row within the loss budget (rank_rescue_cliff). No feasible
    row -> the best-objective row (the rescue is forced on in cliff_safe). -> (row | None, feasible: bool)."""
    if not rows:
        return None, False
    ranked = rank_rescue_cliff(rows, floor)
    if ranked:
        return ranked[0], True
    return max(rows, key=lambda r: (r["guard_ok"], round(r["objective"], 6), _rescue_strict(r))), False


def t_grid(t0: float, step: float, span: float, up: bool) -> list:
    n = int(round(span / step))
    vals = [t0 + (i if up else -i) * step for i in range(n + 1)]
    return sorted({round(min(0.95, max(0.05, v)), 4) for v in vals})


def set_dom(params: dict, domain: str, **kv) -> dict:
    p = copy.deepcopy(params)
    p.setdefault(domain, {}).update(kv)
    return p


def set_global(params: dict, **kv) -> dict:
    p = copy.deepcopy(params)
    p.setdefault("global", {}).update(kv)
    return p


def _jd(o) -> str:
    return json.dumps(o, sort_keys=True, default=C._json_default)


# ----------------------------------------------------------------------------- context
class Ctx:
    """Loaded OOF data + evaluator + bookkeeping shared by all steps."""

    def __init__(self, args):
        self.args = args
        self.s5 = E.s5()
        self.seed = int(V.cfg().get("seed", 2026))
        self.folds = V.run_folds()
        self.weights = E.objective_weights()
        self.cons = {}
        for m in C.MODS:
            info = D.consensus_info(m)
            if info["path"] is None:
                raise FileNotFoundError(f"{D.consensus_path(m)} missing - produced by step S2_corner_study "
                                        f"(python src/s2v2_candidates.py --round 2 --mods EO,IR --steps study)")
            self.cons[m] = info
        self.v1_params = V.read_json(V.inh("v1_stage5/stage5_best_params.json"))
        workers = int(args.workers or self.s5["workers"])
        with V.timed("s5v2_search/load"):
            stems = E.run_stems("train")
            self.units = E.units_for("train", stems)
            self.keys = sorted({E.parse_uid(u)[0] for u in self.units})
            self.df = E.load_split("train", self.keys, workers=workers)
            self.info = dict(self.df.attrs["info"])
            cands = E.cands_by_uid(self.df)
            gt_all = rb.gt_with_causes(C.load_gt())
            self.gt = {k: gt_all[k] for k in self.keys}
            self.gt_uid = {u: self.gt[E.parse_uid(u)[0]] for u in self.units}
            self.ts = E.text_settings()
            self.variant = self.ts["variant"]
            reasons = self.df["rsn_reason"].dropna().unique().tolist() if "rsn_reason" in self.df.columns else []
            self.tabs, self.cids, tmeta = E.build_text_tables(
                reasons, blend=self.ts["text_lam"], sub_frac=self.ts["sub_frac"], sub_draws=self.ts["sub_draws"],
                seed=self.seed)
            self.text_settings = {**self.ts, **tmeta}
        self.info["n_units"] = len(self.units)
        self.info["n_units_without_cand"] = int(sum(u not in cands for u in self.units))
        self.have = {d: {s: self.info["domains"][d].get(f"cover_{s}", 0.0) > 0 for s in D.SIGNALS}
                     for d in V.DOMAINS}
        eo = self.df[self.df["domain"] == "EO"]
        self.eo_have_cls = bool(len(eo) and "p_anom" in eo.columns and eo["p_anom"].notna().any())
        self.eo_have_arch = bool(self.eo_have_cls and {"p_anom_convnext", "p_anom_swin"} <= set(eo.columns)
                                 and eo["p_anom_convnext"].notna().any() and eo["p_anom_swin"].notna().any())
        self.force_snap = bool(self.s5["ir"].get("force_snap", True))
        self.freeze_eo = bool(self.s5["eo"].get("freeze_scores", True))
        self.space = {"EO": eo_space(self.freeze_eo, list(self.s5["eo"].get("search_keys") or []),
                                     self.eo_have_cls, self.eo_have_arch)}
        for d in IR_DOMAINS:
            self.space[d] = ir_space(self.cons["IR"]["geom_allowed"], self.cons["IR"]["geom_src"], self.have[d],
                                     self.force_snap)
        try:
            self.segment_of = V.segment_of()
        except FileNotFoundError as e:
            raise FileNotFoundError(f"strict folds missing ({e}); Stage 0 must run before Stage 5") from None
        self.ev = E.Evaluator(self.units, cands, self.gt, self.tabs, self.cids, workers=workers,
                              cache_entries=int(self.s5["cache_entries"]),
                              n_modules=E.n_modules_train(self.units, self.gt),
                              array_min=int(self.s5["pseudo_min_modules"]))
        self.domains = list(self.ev.domains)
        self.info["array"] = self.ev.array_info
        self.n_eval = 0
        S5DIR.mkdir(parents=True, exist_ok=True)
        self._evals = open(V.guard_write(EVALS_PATH), "a", encoding="utf-8")

    # -- parameters
    def base_params(self) -> dict:
        """Start point: EO = inherited v1 values (frozen) + consensus geometry; IR domains = v2 defaults on the
        search grid, signals that do not exist in the OOF table get weight 0."""
        v1 = self.v1_params
        g = {**D.D1.DEFAULT_GLOBAL, **D.GLOBAL_V2, "reason_mode": "stage4", "mbr_pool": self.ts["pool"],
             "mbr_blend": self.ts["lam"], "mbr_cause_weights": self.ts["cause_weights"]}
        p = {"version": 2, "global": g}
        dflt = D.default_params()
        if self.freeze_eo:
            eo = {**dflt["EO"], **(v1.get("EO") or {})}
            eo.update({k: v1["global"][k] for k in V1_GLOBAL_KEYS if k in (v1.get("global") or {})})
            if eo.get("score_mode") == "learned" and (v1.get("lr") or {}).get("EO"):
                p["lr"] = {"EO": copy.deepcopy(v1["lr"]["EO"])}
            elif eo.get("score_mode") == "learned":
                raise ValueError("inherited v1 EO parameters use score_mode 'learned' but carry no lr['EO'] models")
        else:
            eo = dict(dflt["EO"])
        eo.update(geom_src=self.cons["EO"]["geom_src"], gate=False, rescue=False, v2_rescue=False)
        eo.setdefault("snap_span", 0.95)
        p["EO"] = eo
        rc = self.s5["rescue"]
        for d in IR_DOMAINS:
            m = dict(dflt[d])
            m.update(geom_src=self.cons["IR"]["geom_src"], r_min_nb=int(rc.get("min_nb", 3)))
            if self.force_snap:
                m["snap"] = True
            for w, s in D.FUSE:
                if not self.have[d].get(s, False):
                    m[w] = 0.0
            if not self.have[d].get("f_panel_obbg", False):
                m["w_panel_obbg"] = 0.0
            p[d] = m
        for d in V.DOMAINS:
            for s in self.space[d]:                       # searched values start on the search grid
                p[d][s.name] = snap_value(s, p[d][s.name])
        return p

    def warm_starts(self, base: dict, domain: str) -> list:
        """Extra start points of round 0: the v1-tuned IR geometry / threshold values on the keys v2 shares."""
        if domain == "EO":
            return []
        v1ir = self.v1_params.get("IR") or {}
        kv = {s.name: snap_value(s, v1ir[s.name]) for s in self.space[domain]
              if s.name in v1ir and s.name not in ("t_anom", "snap")}
        return [set_dom(base, domain, **kv)] if kv else []

    # -- evaluation
    def score(self, params: dict, tag: str = ""):
        res = self.ev.evaluate(params)
        o = E.objective(res, self.variant, self.cids, weights=self.weights)
        self.n_eval += 1
        self._evals.write(json.dumps({"i": self.n_eval, "tag": tag, "A": o["A"], "B": o["B"], "A_g": o["A_g"],
                                      "B_g": o["B_g"], "mix": o["mix"], "guard_A": o["guard_A"],
                                      "guard_B": o["guard_B"], "params": params}, default=C._json_default) + "\n")
        self._evals.flush()
        return o, res

    @staticmethod
    def val(o: dict, domain: str) -> float:
        """Guarded block objective of a domain (A for EO / IR_gray, B for IR_pseudo)."""
        v = o[BLOCK_OBJ[domain] + "_g"]
        return float(v) if v is not None else -1.0

    @staticmethod
    def raw(o: dict, domain: str) -> float:
        v = o[BLOCK_OBJ[domain]]
        return float(v) if v is not None else 0.0

    @staticmethod
    def guard(o: dict, domain: str) -> bool:
        return bool(o["guard_" + BLOCK_OBJ[domain]])

    def subsets(self, res: dict, which: str) -> dict:
        return E.subset_stats(res, which, self.variant, self.cids, int(self.s5["n_subsets"]),
                              float(self.s5["subset_frac"]), self.seed, group_of=self.segment_of,
                              weights=self.weights)

    def hot(self, o: dict, domain: str) -> dict:
        """Hotspot view of a domain's objective: soft precision / recall (TIoU terms; IR_pseudo: array images),
        matched GT at IoU >= 0.5 (all images), predictions, min cause recall."""
        tiou = o["sum_A"] if BLOCK_OBJ[domain] == "A" else o["sum_B_array"]
        text = o["sum_A"] if BLOCK_OBJ[domain] == "A" else o["sum_B_text"]
        if tiou is None or text is None:
            return {"P": 0.0, "R": 0.0, "F1": 0.0, "n_pred": 0, "matched": 0, "min_cause_recall": 0.0}
        pc, an = tiou["per_class"]["hotspot"], text["anomaly"]["hotspot"]
        rc = [v for c, v in text["cause_recall"].items() if c.startswith("hotspot")]
        return {"P": float(pc["P_c"]), "R": float(pc["R_c"]), "F1": float(pc["F1_c"]), "n_pred": int(an["n_pred"]),
                "matched": int(an["n_matched_iou50"]), "min_cause_recall": float(min(rc)) if rc else 0.0}

    def fingerprint(self) -> str:
        P = E.table_paths("train")
        cfg_keys = ("trials", "search_rounds", "refine_passes", "select_tol", "top_k_robust", "n_subsets",
                    "subset_frac", "eo", "ir", "gate", "rescue", "objective", "pseudo_min_modules", "variants",
                    "text_score", "text_blend")
        parts = [f"v{STATE_VERSION}", _jd(self.folds), self.variant, str(V.SMOKE), _jd(self.text_settings),
                 _jd({k: self.s5.get(k) for k in cfg_keys}), _jd(self.cons),
                 _jd({d: [s.__dict__ for s in self.space[d]] for d in V.DOMAINS}), _jd(sorted(self.units))]
        files = list(P.values()) + [D.consensus_path(m) for m in C.MODS]
        files += [V.inh("v1_stage5/stage5_best_params.json"), V.CKPT / "vlm_reason_v2" / "mbr_params.json",
                  V.folds_path()]
        for p in files:
            parts.append(f"{p}:{p.stat().st_mtime_ns if p.exists() else 0}")
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]

    def input_fingerprints(self) -> dict:
        P = E.table_paths("train")
        files = {**{k: v for k, v in P.items()}, **{f"consensus_{m}": D.consensus_path(m) for m in C.MODS}}
        return {"state": self.fingerprint(),
                **{k: {"path": str(p), "mtime_ns": p.stat().st_mtime_ns if p.exists() else None}
                   for k, p in files.items()}}

    def close(self):
        self.ev.close()
        self._evals.close()


# ----------------------------------------------------------------------------- state
def save_state(st: dict):
    V.write_json(STATE_PATH, st)                          # atomic (tmp + rename)


def load_state(ctx: Ctx, force_all: bool) -> dict:
    fp = ctx.fingerprint()
    st = V.read_json(STATE_PATH) if STATE_PATH.exists() else None
    if st is not None and (force_all or st.get("fingerprint") != fp):
        why = "--force search" if force_all else "inputs changed (tables / config / consensus / text score)"
        print(f"[s5v2_search] resetting search state: {why}", flush=True)
        st = None
    if st is None:
        ctx._evals.close()
        for p in (STUDY_DB, EVALS_PATH):
            if p.exists():
                V.guard_write(p).unlink()
        ctx._evals = open(V.guard_write(EVALS_PATH), "a", encoding="utf-8")
        base = ctx.base_params()
        o, _ = ctx.score(base, "init")
        st = {"fingerprint": fp, "steps_done": [], "best": base, "init": E.compact_objective(o), "blocks": {}}
        save_state(st)
    return st


def read_evals() -> list:
    if not EVALS_PATH.exists():
        return []
    out = []
    with open(EVALS_PATH, encoding="utf-8") as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue                                  # torn last line after a kill
    return out


# ----------------------------------------------------------------------------- step: search
def _optuna():
    try:
        import optuna
    except ImportError:
        print("[s5v2_search] WARN optuna is not installed: seeded random search is used instead", flush=True)
        return None
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    return optuna


def _block_optuna(optuna, ctx: Ctx, name: str, base: dict, dom: str, n_trials: int, seed: int, warm: list):
    # static search space (no conditional parameters) -> multivariate TPE never falls back to independent sampling
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=max(5, n_trials // 5))
    study = optuna.create_study(study_name=name, storage=f"sqlite:///{V.guard_write(STUDY_DB)}",
                                direction="maximize", sampler=sampler, load_if_exists=True)
    sp = ctx.space[dom]
    if not study.trials:
        for w in [base] + warm:
            study.enqueue_trial({s.name: snap_value(s, D.resolve_params(w, dom)[s.name]) for s in sp},
                                skip_if_exists=True)

    def objective(trial):
        p = copy.deepcopy(base)
        for s in sp:
            if s.kind == "c":
                p[dom][s.name] = trial.suggest_categorical(s.name, list(s.choices))
            else:
                p[dom][s.name] = round(trial.suggest_float(s.name, s.lo, s.hi, step=s.step), 6)
        o, _ = ctx.score(p, name)
        trial.set_user_attr("params", json.dumps(p, default=C._json_default))
        return ctx.val(o, dom)

    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if n_trials - done > 0:
        study.optimize(objective, n_trials=n_trials - done, gc_after_trial=False, show_progress_bar=False)
    ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and "params" in t.user_attrs]
    ok.sort(key=lambda t: -t.value)
    return [(json.loads(t.user_attrs["params"]), t.value) for t in ok]


def _block_random(ctx: Ctx, name: str, base: dict, dom: str, n_trials: int, seed: int, warm: list):
    rng = np.random.default_rng(seed)
    out = []
    starts = [base] + warm
    for i in range(n_trials):
        p = copy.deepcopy(base)
        if i < len(starts):
            p[dom].update({s.name: snap_value(s, D.resolve_params(starts[i], dom)[s.name]) for s in ctx.space[dom]})
        else:
            for s in ctx.space[dom]:
                if s.kind == "c":
                    p[dom][s.name] = s.choices[int(rng.integers(len(s.choices)))]
                else:
                    n = int(round((s.hi - s.lo) / s.step))
                    p[dom][s.name] = s.snap(s.lo + int(rng.integers(n + 1)) * s.step)
        o, _ = ctx.score(p, name)
        out.append((p, ctx.val(o, dom)))
    out.sort(key=lambda t: -t[1])
    return out


def step_search(ctx: Ctx, st: dict):
    optuna = _optuna()
    st["search_engine"] = "optuna-tpe" if optuna else "random"
    rounds = max(1, int(ctx.s5["search_rounds"]))
    trials = ctx.s5["trials"]
    blocks = [(r, d) for r in range(rounds) for d in ctx.domains]
    t0 = time.time()
    for r, d in blocks:
        name = f"r{r}_{d}"
        per = max(2, int(trials.get(d, 0) if isinstance(trials, dict) else trials))
        if not ctx.space[d]:
            st["blocks"][name] = {"done": True, "skipped": "empty search space"}
            continue
        b = st["blocks"].setdefault(name, {})
        if b.get("done"):
            continue
        if "base" not in b:
            b["base"] = copy.deepcopy(st["best"])
            prev = st["blocks"].get(f"r{r - 1}_{d}", {})
            b["warm"] = prev.get("top", []) if r > 0 else ctx.warm_starts(b["base"], d)
            save_state(st)
        o0, _ = ctx.score(b["base"], f"base_{name}")
        v0 = ctx.val(o0, d)
        seed = ctx.seed + 7919 * (r + 1) + 104729 * V.DOMAINS.index(d)
        with V.timed(f"s5v2_search/search/{name} ({per} trials)"):
            if optuna:
                ranked = _block_optuna(optuna, ctx, name, b["base"], d, per, seed, b.get("warm", []))
            else:
                ranked = _block_random(ctx, name, b["base"], d, per, seed, b.get("warm", []))
        if not ranked:
            raise RuntimeError(f"search block {name}: no completed trial")
        b["top"] = [p for p, _ in ranked[:5]]
        b["best_obj"], b["base_obj"] = ranked[0][1], v0
        b["done"] = True
        if ranked[0][1] > v0:
            st["best"] = ranked[0][0]
        print(f"  block {name}: best {BLOCK_OBJ[d]} {ranked[0][1]:.5f}  (block start {v0:.5f})", flush=True)
        save_state(st)
    o, _ = ctx.score(st["best"], "search_end")
    st["search_summary"] = {"engine": st["search_engine"], "trials": trials, "blocks": len(blocks),
                            "best": E.compact_objective(o), "sec": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- step: refine
def step_refine(ctx: Ctx, st: dict):
    best = copy.deepcopy(st["best"])
    o_start, _ = ctx.score(best, "refine_start")
    hist = []
    for ps in range(max(0, int(ctx.s5["refine_passes"]))):
        improved = False
        for d in ctx.domains:
            o, _ = ctx.score(best, f"refine_{d}")
            cur_obj = ctx.val(o, d)
            for sp in ctx.space[d]:
                cur = D.resolve_params(best, d)[sp.name]
                scored = []
                for v in sp.neighbours(cur):
                    oc, _ = ctx.score(set_dom(best, d, **{sp.name: v}), f"refine_{d}")
                    scored.append((ctx.val(oc, d), v))
                if scored:
                    ob, v = max(scored, key=lambda t: t[0])
                    if ob > cur_obj + 1e-6:
                        hist.append({"pass": ps, "domain": d, "param": sp.name, "from": cur, "to": v,
                                     "obj": round(ob, 6), "gain": round(ob - cur_obj, 6)})
                        best, cur_obj, improved = set_dom(best, d, **{sp.name: v}), ob, True
        if not improved:
            break
    o_end, _ = ctx.score(best, "refine_end")
    st["refine"] = {"history": hist, "start": E.compact_objective(o_start), "end": E.compact_objective(o_end)}
    st["best"] = best                 # coordinate descent only accepts strict gains of the block objective


# ----------------------------------------------------------------------------- step: select
def step_select(ctx: Ctx, st: dict):
    primary = copy.deepcopy(st["best"])
    evals = read_evals()
    tol = float(ctx.s5["select_tol"])
    out = {"tol": tol, "domains": {}}
    for d in ctx.domains:
        which = BLOCK_OBJ[d]
        rows = {}
        for r in evals:
            tag = str(r.get("tag", ""))
            # only parameter sets proposed by the search itself (TPE blocks / coordinate descent of this domain)
            if not (tag == f"refine_{d}" or re.fullmatch(rf"r\d+_{re.escape(d)}", tag)):
                continue
            if not r.get("guard_" + which) or r.get(which + "_g") is None:
                continue
            sig = _jd(r["params"].get(d))
            if sig not in rows or r[which + "_g"] > rows[sig][which + "_g"]:
                rows[sig] = r
        ranked = sorted(rows.values(), key=lambda r: -r[which + "_g"])[: int(ctx.s5["top_k_robust"])]
        cand, seen = [primary[d]], {_jd(primary[d])}
        for r in ranked:
            sig = _jd(r["params"][d])
            if sig not in seen:
                seen.add(sig)
                cand.append(r["params"][d])
        table = []
        for i, pd_ in enumerate(cand):
            p = copy.deepcopy(primary)
            p[d] = copy.deepcopy(pd_)
            o, res = ctx.score(p, f"select_{d}")
            sub = ctx.subsets(res, which)
            table.append({"rank": i, "objective": ctx.raw(o, d), "guard_ok": ctx.guard(o, d),
                          "subset_mean": sub["mean"], "subset_p10": sub["p10"], "subset_min": sub["min"],
                          "subset_std": sub["std"], "params": pd_})
        any_guard = any(t["guard_ok"] for t in table)
        pool = [t for t in table if t["guard_ok"] or not any_guard]
        top = max(t["objective"] for t in pool)
        elig = [t for t in pool if t["objective"] >= top - tol]
        choice = max(elig, key=lambda t: (t["subset_p10"], t["objective"]))
        primary[d] = copy.deepcopy(choice["params"])
        out["domains"][d] = {"objective": which, "chosen_rank": choice["rank"],
                             "table": [{k: v for k, v in t.items() if k != "params"} for t in table]}
        print(f"  select {d}: rank {choice['rank']} {which} {choice['objective']:.5f} "
              f"p10 {choice['subset_p10']:.5f}", flush=True)
    # IR: snap is forced on during the search; it is disabled only if it LOSES more than snap_fallback_loss
    out["snap_fallback"] = {}
    if ctx.force_snap:
        loss = float(ctx.s5["ir"].get("snap_fallback_loss", 0.001))
        for d in (x for x in IR_DOMAINS if x in ctx.domains):
            o_on, _ = ctx.score(set_dom(primary, d, snap=True), f"snap_{d}")
            o_off, _ = ctx.score(set_dom(primary, d, snap=False), f"snap_{d}")
            off_better = ctx.val(o_off, d) - ctx.val(o_on, d)
            disable = off_better > loss
            primary = set_dom(primary, d, snap=not disable)
            out["snap_fallback"][d] = {"objective_snap_on": ctx.val(o_on, d), "objective_snap_off": ctx.val(o_off, d),
                                       "loss_of_snap": off_better, "max_loss": loss, "snap": not disable}
            print(f"  snap {d}: on {ctx.val(o_on, d):.5f} off {ctx.val(o_off, d):.5f} -> "
                  f"{'DISABLED' if disable else 'kept on'}", flush=True)
    st["primary"] = primary
    st["select"] = out


# ----------------------------------------------------------------------------- step: gate
def step_gate(ctx: Ctx, st: dict):
    G = ctx.s5["gate"]
    tol, tie = float(ctx.s5["select_tol"]), float(G.get("tie_tol", 1e-4))
    primary = copy.deepcopy(st["primary"])
    out = {}
    for d in (x for x in IR_DOMAINS if x in ctx.domains):
        o_off, _ = ctx.score(set_dom(primary, d, gate=False), f"gate_{d}")
        v_off = ctx.val(o_off, d)
        rows = []
        for k, t, u in itertools.product(G["k"], G["t_det"], G["u_min"]):
            o, _ = ctx.score(set_dom(primary, d, gate=True, g_k=int(k), g_t_det=float(t), g_u=float(u)), f"gate_{d}")
            h = ctx.hot(o, d)
            rows.append({"g_k": int(k), "g_t_det": float(t), "g_u": float(u), "objective": ctx.val(o, d),
                         "guard_ok": ctx.guard(o, d), "n_pred_hotspot": h["n_pred"], "matched": h["matched"],
                         "P_hotspot": round(h["P"], 5), "R_hotspot": round(h["R"], 5)})
        pick = pick_gate(rows, tie)
        keep = pick["objective"] >= v_off - tol
        primary = set_dom(primary, d, gate=bool(keep), g_k=pick["g_k"], g_t_det=pick["g_t_det"], g_u=pick["g_u"])
        best = max(r["objective"] for r in rows)
        out[d] = {"objective_gate_off": v_off, "best_grid_objective": best, "pick": pick, "gate": bool(keep),
                  "n_within_tie_tol": int(sum(r["objective"] >= best - tie for r in rows)), "tie_tol": tie,
                  "why": ("gate on: objective within select_tol of gate off" if keep else
                          f"gate off: it lowers the objective by {v_off - pick['objective']:.5f} > {tol}"),
                  "table": rows}
        print(f"  gate {d}: off {v_off:.5f}  pick k={pick['g_k']} t_det={pick['g_t_det']} u={pick['g_u']} "
              f"{pick['objective']:.5f} -> {'on' if keep else 'OFF'}", flush=True)
    st["primary"] = primary
    st["gate"] = out


# ----------------------------------------------------------------------------- step: rescue
def rescue_setting(params: dict, domain: str) -> dict | None:
    r = D.resolve_params(params, domain)
    return {k: r[k] for k in D.RESCUE_KEYS + ("r_min_nb",)} if r["rescue"] else None


def step_rescue(ctx: Ctx, st: dict):
    R = ctx.s5["rescue"]
    accept = str(R.get("accept", "both"))
    if accept not in ("both", "objective"):
        raise ValueError(f"stage5.rescue.accept must be 'both' or 'objective', got {accept!r}")
    primary = copy.deepcopy(st["primary"])
    out = {}
    grid = list(itertools.product(R["z_min"], R["d95n_min"], R["u_min"], R["rank_max"], R["det_min"]))
    for d in (x for x in IR_DOMAINS if x in ctx.domains):
        which = BLOCK_OBJ[d]
        if not all(ctx.have[d].get(s, False) for s in ("v3_zmax", "v3_n_nb", "v3_d95_n", "u3_d99", "v3_score")):
            primary = set_dom(primary, d, rescue=False)
            out[d] = {"skipped": "thermal_v3 columns missing in the OOF table"}
            print(f"  rescue {d}: skipped (thermal_v3 columns missing)", flush=True)
            continue
        p_off = set_dom(primary, d, rescue=False)
        o0, res0 = ctx.score(p_off, f"rescue_{d}")
        v0, sub0, h0 = ctx.val(o0, d), ctx.subsets(res0, which), ctx.hot(o0, d)
        rows = []
        with V.timed(f"s5v2_search/rescue/{d} ({len(grid)} pts)"):
            for z, dn, u, rk, dm in grid:
                kv = {"r_z": float(z), "r_d95n": float(dn), "r_u": float(u), "r_rank": int(rk), "r_det": float(dm),
                      "r_min_nb": int(R.get("min_nb", 3))}
                o, _ = ctx.score(set_dom(primary, d, rescue=True, **kv), f"rescue_{d}")
                h = ctx.hot(o, d)
                rows.append({**kv, "objective": ctx.val(o, d), "guard_ok": ctx.guard(o, d), "matched": h["matched"],
                             "recall": h["R"], "precision": h["P"], "n_pred": h["n_pred"]})
        ranked = sorted(rows, key=lambda r: (-r["objective"], r["n_pred"]))
        pick, checked = None, []
        for r in ranked[: int(ctx.s5["rescue_primary_checks"])]:
            if r["objective"] <= v0 + 1e-6 or not (r["guard_ok"] or not ctx.guard(o0, d)):
                break
            kv = {k: r[k] for k in D.RESCUE_KEYS + ("r_min_nb",)}
            if accept == "objective":
                pick = r
                break
            sub = ctx.subsets(ctx.ev.evaluate(set_dom(primary, d, rescue=True, **kv)), which)
            checked.append({**kv, "objective": r["objective"], "subset_p10": sub["p10"]})
            if sub["p10"] > sub0["p10"] + 1e-9:
                pick = {**r, "subset_p10": sub["p10"]}
                break
        if pick:
            primary = set_dom(primary, d, rescue=True, **{k: pick[k] for k in D.RESCUE_KEYS + ("r_min_nb",)})
        else:
            primary = p_off
        best = ranked[0] if ranked else None
        out[d] = {"base": {"objective": v0, "subset_p10": sub0["p10"], "matched": h0["matched"],
                           "recall": h0["R"], "n_pred": h0["n_pred"], "guard_ok": ctx.guard(o0, d)},
                  "n_grid": len(rows), "accept": accept,
                  "best": best,
                  "primary": {"enabled": pick is not None, "setting": pick, "checked": checked,
                              "why": ("objective and subset p10 both improve" if pick and accept == "both" else
                                      "objective improves" if pick else
                                      "no grid point improves the objective" if not checked else
                                      "objective improves but subset p10 does not")},
                  "table": rows}
        print(f"  rescue {d}: base {v0:.5f} p10 {sub0['p10']:.5f}; best grid "
              f"{best['objective'] if best else float('nan'):.5f}; primary "
              f"{'ON ' + _jd({k: pick[k] for k in D.RESCUE_KEYS}) if pick else 'off'} "
              f"({out[d]['primary']['why']})", flush=True)
    st["primary"] = primary
    st["rescue"] = out


# ----------------------------------------------------------------------------- step: ablate
def ablations(ctx: Ctx, p0: dict, d: str) -> list:
    """[(id, description, params)] for one domain; every entry changes only params[d] (or global.geom_strict)."""
    r = D.resolve_params(p0, d)
    loose = set_global(p0, geom_strict=False)
    out = [("full", "primary parameters", p0)]
    for g in D.GEOM_COLS:
        if g != r["geom_src"]:
            col = D.GEOM_COLS[g]
            if ctx.info["domains"][d].get(f"cover_{col}", 1.0 if col == "poly" else 0.0) > 0:
                out.append((f"geom_{g}", f"geometry source {g} ({col}) instead of {r['geom_src']}",
                            set_dom(loose, d, geom_src=g)))
    out += [("snap_off" if r["snap"] else "snap_on", "mask snapping toggled", set_dom(p0, d, snap=not r["snap"])),
            ("keep_off", "no score threshold (every candidate kept)", set_dom(p0, d, keep=False)),
            ("mask_filter_off", "black-background (mask_frac) filter off", set_dom(p0, d, mask_filter=False)),
            ("dedup_off", "polygon NMS + union-cover suppression off", set_dom(p0, d, nms=False, union_cover=False)),
            ("recover_off", "uncovered-foreground recovery off", set_dom(p0, d, recover=False)),
            ("dilate_off", "outward dilation off", set_dom(p0, d, dilate=False)),
            ("mutex_off", "mutual exclusion off", set_dom(p0, d, mutex=False))]
    if d == "EO":
        return out
    zero = {w: 0.0 for w in D.FUSE_W}
    det = {w: r[w] for w, s in D.FUSE if s in D.DET_SIGNALS}
    cls = {w: r[w] for w, s in D.FUSE if s in D.CLS_SIGNALS}
    out += [("gate_off" if r["gate"] else "gate_on", "anti-veto gate toggled", set_dom(p0, d, gate=not r["gate"])),
            ("rescue_off" if r["rescue"] else "rescue_on", "dual-condition rescue toggled (stored grid point)",
             set_dom(p0, d, rescue=not r["rescue"])),
            ("gate_rescue_off", "no gate and no rescue (threshold on s_fuse only)",
             set_dom(p0, d, gate=False, rescue=False))]
    if sum(det.values()) > 0:
        out.append(("detector_only", "fusion of the three localisers only (no classifier, no thermal level)",
                    set_dom(p0, d, **{**zero, **det})))
    if sum(cls.values()) > 0:
        out.append(("classifier_only", "fusion of the Stage-3 classifier outputs only",
                    set_dom(p0, d, **{**zero, **cls})))
    if r["w_u3"] > 0:
        out.append(("no_u3", "thermal_v3 level removed from the fusion", set_dom(p0, d, w_u3=0.0)))
        out.append(("u3_only", "thermal_v3 level alone as anomaly score", set_dom(p0, d, **{**zero, "w_u3": 1.0})))
    out.append(("equal_fusion", "equal weights on every available signal",
                set_dom(p0, d, **{w: (1.0 if ctx.have[d].get(s, False) else 0.0) for w, s in D.FUSE})))
    return out


def step_ablate(ctx: Ctx, st: dict):
    p0 = st["primary"]
    out = {}
    for d in ctx.domains:
        which = BLOCK_OBJ[d]
        rows, base = [], None
        for aid, desc, p in ablations(ctx, p0, d):
            o, res = ctx.score(p, f"ablate_{d}")
            v = ctx.val(o, d)
            if base is None:
                base = v
            s_dom = E.summarize({d: res[d]}, None, ctx.variant, ctx.cids)
            rows.append({"id": aid, "desc": desc, "objective": v, "delta": v - base, "which": which,
                         "guard_ok": ctx.guard(o, d), "mix": o["mix"],
                         "F1_c": {c: s_dom["per_class"][c]["F1_c"] for c in s_dom["classes_used"]},
                         "n_pred": {c: s_dom["per_class"][c]["n_pred"] for c in fastscore.CLASSES},
                         "subset_p10": ctx.subsets(res, which)["p10"]})
            print(f"  ablate {d:<9} {aid:<16} {v:.5f} ({v - base:+.5f})", flush=True)
        out[d] = rows
    st["ablation"] = out


# ----------------------------------------------------------------------------- step: variants
def _variant_domain(ctx: Ctx, base: dict, d: str, up: bool, max_loss: float, step: float, span: float,
                    v0: float, p10_0: float, tag: str, both: bool = False) -> dict:
    """t_anom line search of one IR domain on top of `base` (gate / rescue already set). Feasible: guard ok,
    objective >= (1 - max_loss) * primary's and subset p10 >= (1 - max_loss) * primary's p10 (checked lazily in
    preference order). up = high_prec: max hotspot precision, then objective. down = cliff_safe: max min-cause
    recall, then hotspot recall, then the LOWEST t_anom. both: thresholds below AND above the start value."""
    which = BLOCK_OBJ[d]
    t0 = float(D.resolve_params(base, d)["t_anom"])
    ts = sorted(set(t_grid(t0, step, span, True)) | set(t_grid(t0, step, span, False))) if both \
        else t_grid(t0, step, span, up)
    table = []
    for t in ts:
        p = set_dom(base, d, t_anom=t)
        o, res = ctx.score(p, tag)
        h = ctx.hot(o, d)
        table.append({"t_anom": t, "objective": ctx.raw(o, d), "guard_ok": ctx.guard(o, d), "precision": h["P"],
                      "recall": h["R"], "matched": h["matched"], "n_pred": h["n_pred"],
                      "min_cause_recall": h["min_cause_recall"], "_res": res})
    lim = v0 * (1 - max_loss) if v0 > 0 else v0
    feas = [t for t in table if t["guard_ok"] and t["objective"] >= lim]
    if up:
        pref = lambda t: (round(t["precision"], 6), round(t["objective"], 6), t["t_anom"])  # noqa: E731
    else:
        pref = lambda t: (round(t["min_cause_recall"], 6), round(t["recall"], 4), -t["t_anom"])  # noqa: E731
    pick, rejected = None, []
    for t in sorted(feas, key=pref, reverse=True):
        sub = ctx.subsets(t["_res"], which)
        t["subset_p10"] = sub["p10"]
        if sub["p10"] >= p10_0 * (1 - max_loss) - 1e-12 or p10_0 <= 0:
            pick = t
            break
        rejected.append({"t_anom": t["t_anom"], "objective": round(t["objective"], 5),
                         "subset_p10": round(sub["p10"], 5)})
    feasible = pick is not None
    if pick is None:                                      # nothing within the budget: stay at the start threshold
        pick = min(table, key=lambda t: abs(t["t_anom"] - t0))
    clean = lambda t: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in t.items()  # noqa: E731
                       if k != "_res"}
    return {"t_anom": pick["t_anom"], "t_anom_start": t0, "feasible": feasible, "pick": clean(pick),
            "n_feasible_objective": len(feas), "rejected_unstable": rejected[:20], "max_rel_loss": max_loss,
            "table": [clean(t) for t in table]}


def _high_prec_domain(ctx: Ctx, params: dict, d: str, vc: dict, max_loss: float, step: float, span: float,
                      v0: float, p10_0: float, prec0: float = 0.0) -> tuple:
    """high_prec of one IR domain -> (report, base params). Attempts, first feasible wins (an attempt whose best
    point has a LOWER hotspot precision than primary's `prec0` is not a high-precision variant and is skipped):
      1. gate / rescue as configured (off): raise t_anom. When primary's gate is ON, the threshold of primary was
         tuned WITH the gate carrying part of the detections, so switching the gate off can leave no feasible
         point above it: the line search then also covers thresholds below primary's (whole range).
      2. primary's own gate setting, rescue off: raise t_anom.
      3. primary's parameters of the domain unchanged (always within the budget).
    The variant therefore never leaves the loss budget just to honour `gate: false`."""
    r0 = D.resolve_params(params, d)
    g_cfg, r_cfg = bool(vc.get("gate", False)), bool(vc.get("rescue", False))
    attempts = [("configured", {"gate": g_cfg, "rescue": r_cfg}, bool(r0["gate"]) and not g_cfg)]
    if bool(r0["gate"]) != g_cfg:
        attempts.append(("primary_gate", {"gate": bool(r0["gate"]), "rescue": r_cfg}, False))
    tried = []
    for name, kv, both in attempts:
        base = set_dom(params, d, **kv)
        r = _variant_domain(ctx, base, d, True, max_loss, step, 0.9 if both else span, v0, p10_0,
                            f"variant_hp_{d}", both=both)
        below = bool(r["feasible"] and float(r["pick"]["precision"]) < prec0 - 1e-5)
        tried.append({"attempt": name, **kv, "both_directions": both, "feasible": r["feasible"],
                      "n_feasible_objective": r["n_feasible_objective"],
                      "precision": r["pick"]["precision"] if r["feasible"] else None,
                      "precision_below_primary": below})
        if r["feasible"] and not below:
            r.update(gate=kv["gate"], rescue=kv["rescue"], attempt=name, attempts=tried)
            return r, base
    base = copy.deepcopy(params)                          # 3. primary unchanged
    o, _ = ctx.score(base, f"variant_hp_{d}")
    h = ctx.hot(o, d)
    t0 = float(r0["t_anom"])
    pick = {"t_anom": t0, "objective": round(ctx.raw(o, d), 5), "guard_ok": ctx.guard(o, d),
            "precision": round(h["P"], 5), "recall": round(h["R"], 5), "matched": h["matched"], "n_pred": h["n_pred"]}
    print(f"[s5v2_search] WARN high_prec {d}: no threshold within the loss budget that keeps primary's hotspot "
          f"precision ({prec0:.4f}) with the gate off or on - primary's parameters are kept for this domain",
          flush=True)
    return ({"t_anom": t0, "t_anom_start": t0, "feasible": True, "pick": pick, "n_feasible_objective": 0,
             "rejected_unstable": [], "max_rel_loss": max_loss, "table": [], "gate": bool(r0["gate"]),
             "rescue": bool(r0["rescue"]), "attempt": "primary_unchanged", "attempts": tried}, base)


def _cliff_rescue_point(ctx: Ctx, params: dict, d: str, gate: bool, rows: list, max_loss: float, v0: float,
                        p10_0: float) -> tuple:
    """Rescue grid point of cliff_safe for one IR domain -> (row | None, within budget: bool). The grid rows were
    scored on primary's gate setting and without the subset check, so the best-recall rows are re-checked here
    with cliff_safe's gate: objective AND subset p10 within the loss budget (the first `rescue_primary_checks`
    rows in preference order). Nothing passes -> pick_rescue_cliff's row (the rescue is forced on)."""
    floor = v0 * (1 - max_loss) if v0 > 0 else v0
    which = BLOCK_OBJ[d]
    for r in rank_rescue_cliff(rows, floor)[: int(ctx.s5["rescue_primary_checks"])]:
        kv = {k: r[k] for k in D.RESCUE_KEYS + ("r_min_nb",)}
        o, res = ctx.score(set_dom(params, d, gate=gate, rescue=True, **kv), f"variant_cs_{d}")
        if not ctx.guard(o, d) or ctx.raw(o, d) < floor:
            continue
        if p10_0 <= 0 or ctx.subsets(res, which)["p10"] >= p10_0 * (1 - max_loss) - 1e-12:
            return r, True
    return pick_rescue_cliff(rows, floor)[0], False


def step_variants(ctx: Ctx, st: dict):
    p0 = st["primary"]
    o0, res0 = ctx.score(p0, "variants")
    vc_all = ctx.s5["variants"]
    cs = vc_all.get("cliff_safe") or {}
    step, span = float(cs.get("t_anom_step", 0.02)), float(cs.get("t_anom_span", 0.4))
    out = {"base": E.compact_objective(o0), "t_anom_step": step, "t_anom_span": span}
    ir = [x for x in IR_DOMAINS if x in ctx.domains]
    base0 = {d: {"v": ctx.raw(o0, d), "p10": ctx.subsets(res0, BLOCK_OBJ[d])["p10"], "P": ctx.hot(o0, d)["P"]}
             for d in ir}
    out["base_hotspot_precision"] = {d: round(base0[d]["P"], 5) for d in ir}
    for vname in ("high_prec", "cliff_safe"):
        vc = vc_all.get(vname) or {}
        max_loss = float(vc.get("max_loss", 0.02))
        params = copy.deepcopy(p0)
        rep = {}
        for d in ir:
            v0, p10_0 = base0[d]["v"], base0[d]["p10"]
            if vname == "high_prec":
                r, base = _high_prec_domain(ctx, params, d, vc, max_loss, step, span, v0, p10_0, base0[d]["P"])
            else:
                kv = {"gate": bool(vc.get("gate", True))}
                rrows = ((st.get("rescue") or {}).get(d) or {}).get("table") or []
                rpick, rfeas = _cliff_rescue_point(ctx, params, d, kv["gate"], rrows, max_loss, v0, p10_0) \
                    if bool(vc.get("rescue", True)) else (None, False)
                if bool(vc.get("rescue", True)) and rpick is not None:
                    kv.update(rescue=True, **{k: rpick[k] for k in D.RESCUE_KEYS + ("r_min_nb",)})
                elif bool(vc.get("rescue", True)) and all(
                        ctx.have[d].get(s, False) for s in ("v3_zmax", "v3_n_nb", "v3_d95_n", "u3_d99", "v3_score")):
                    kv.update(rescue=True)                # no grid table (rescue step skipped): the stored point
                base = set_dom(params, d, **kv)
                r = _variant_domain(ctx, base, d, False, max_loss, step, span, v0, p10_0, f"variant_cs_{d}")
                r["gate"], r["rescue"] = kv["gate"], rescue_setting(base, d)
                r["rescue_point_feasible"] = bool(rfeas)
            params = set_dom(base, d, t_anom=r["t_anom"])
            rep[d] = r
            print(f"  {vname} {d}: t_anom {r['t_anom_start']} -> {r['t_anom']} "
                  f"{BLOCK_OBJ[d]} {r['pick']['objective']:.5f} (primary {v0:.5f}) precision "
                  f"{r['pick']['precision']:.4f} recall {r['pick']['recall']:.4f} "
                  f"{'' if r['feasible'] else '[NOT within the loss budget]'}", flush=True)
        st[vname] = params
        out[vname] = rep
    st["variants"] = out


# ----------------------------------------------------------------------------- step: final
def verify_with_fastscore(ctx: Ctx, res: dict, preds_uid: dict) -> dict:
    """Independent re-score of the final predictions with v1 fastscore + reasonbank.make_sent_score (exact S and
    robust S_loo; lookup tables for sentences outside the bank, so no live BERTScore): A and B must equal the
    engine's cached-statistics aggregation."""
    bank = rb.load_bank()["cand_index"]
    uids = sorted(ctx.units)
    jobs = [(u, preds_uid.get(u, []), ctx.gt_uid.get(u, [])) for u in uids]
    n = max(1, min(8, ctx.ev.workers))
    if n > 1 and len(jobs) > 8:
        with V.pool(n) as pool:
            stats = dict(pool.map(fastscore._stats_job, jobs, chunksize=max(1, len(jobs) // (n * 4))))
    else:
        stats = dict(fastscore._stats_job(j) for j in jobs)
    out, diffs = {}, []
    for v, robust in (("exact", False), ("robust", True)):
        rs = rb.make_sent_score(robust=robust)
        lookup = E.sent_score_fn(ctx.tabs, ctx.cids, v)
        fn = lambda r, c, rs=rs, lookup=lookup: rs(r, c) if r.strip() in bank else lookup(r, c)  # noqa: E731
        fs = E.fastscore_objective(preds_uid, ctx.gt_uid, fn, ctx.units, ctx.ev.array_uids(), stats=stats)
        en = E.objective(res, v, ctx.cids, weights=ctx.weights)
        for k in ("A", "B"):
            out[f"{k}_{v}_fastscore"], out[f"{k}_{v}_engine"] = fs[k], en[k]
            if (fs[k] is None) != (en[k] is None):
                raise RuntimeError(f"engine / fastscore disagree on the presence of {k}: {fs[k]} vs {en[k]}")
            if fs[k] is not None:
                diffs.append(abs(fs[k] - en[k]))
    out["max_abs_diff"] = float(max(diffs)) if diffs else 0.0
    return out


def _fold_label(u: str) -> str:
    return f"fold{V.fold_of().get(E.stem_of(u), -1)}"


def step_final(ctx: Ctx, st: dict):
    grp = C.groups()
    final = {}
    for name in VARIANT_NAMES:
        p = copy.deepcopy(st[name])
        with V.timed(f"s5v2_search/final/{name}"):
            res = ctx.ev.evaluate(p)
            pm = ctx.ev.predict(p)
            preds = {E.uid_of(*k): v[0] for k, v in pm.items()}
            metas = {E.uid_of(*k): v[1] for k, v in pm.items()}
            objs_by_variant = {v: E.objective(res, v, ctx.cids, weights=ctx.weights) for v in E.VARIANTS}
            o = objs_by_variant[ctx.variant]
            verify = verify_with_fastscore(ctx, res, preds)
            if verify["max_abs_diff"] > 1e-9:
                raise RuntimeError(f"engine / fastscore mismatch for {name}: {verify}")
            subs = {w: ctx.subsets(res, w) for w in ("A", "B", "mix")}
            per_dom = {}
            for d in ctx.domains:
                one = {d: res[d]}
                r = D.resolve_params(p, d)
                per_dom[d] = {
                    "summary": E.compact(E.summarize(one, None, ctx.variant, ctx.cids)),
                    "by_fold": E.breakdown(one, _fold_label, ctx.variant, ctx.cids),
                    "by_group": E.breakdown(one, lambda u: grp.get(E.stem_of(u), "?"), ctx.variant, ctx.cids),
                    "geom_src": r["geom_src"], "t_anom": r["t_anom"], "snap": bool(r["snap"]),
                }
                if d != "EO":
                    per_dom[d].update(
                        fuse_weights=D.fuse_weights(r), gate=bool(r["gate"]),
                        gate_params={k: r[k] for k in D.GATE_KEYS}, rescue=rescue_setting(p, d),
                        hotspot=ctx.hot(o, d),
                        emitted={k: int(sum(bool(m.get(k)) for u in ctx.ev.dom_uids[d] for m in metas.get(u, [])))
                                 for k in ("gate_fire", "rescued")},
                        array_only=E.compact(E.summarize({d: res[d].take(np.flatnonzero(res[d].array))}, None,
                                                         ctx.variant, ctx.cids)) if d == "IR_pseudo" else None)
            final[name] = {"objective": E.compact_objective(o),
                           "by_text_variant": {v: {k: objs_by_variant[v][k] for k in ("A", "B", "B_all", "mix")}
                                               for v in E.VARIANTS},
                           "per_cause": {"A": (o["sum_A"] or {}).get("per_cause"),
                                         "B": (o["sum_B_text"] or {}).get("per_cause")},
                           "domains": per_dom, "subsets": subs, "verify": verify}
            V.save_df(E.image_stats_frame_v2(res, ctx.cids, ctx.variant), V.OOF / f"stage5_image_stats_{name}.parquet")
            V.save_df(E.meta_frame_v2(preds, metas), V.OOF / f"stage5_pred_meta_{name}.parquet")
            V.write_json(V.OOF / f"stage5_pred_{name}.json", preds)
            p["meta"] = {"variant": name, "text_score": ctx.variant,
                         "objective": {k: o[k] for k in ("A", "B", "B_all", "mix")},
                         "guard": {"A": o["guard_A"], "B": o["guard_B"]},
                         "subset_p10": {w: subs[w]["p10"] for w in subs},
                         "eo_oof_leaky_v1": True, "eo_frozen_to_v1": ctx.freeze_eo,
                         "vlm_oof_leaky": bool(ctx.ts["vlm_oof_leaky"]),
                         "array": ctx.ev.array_info, "folds": ctx.folds, "smoke": V.SMOKE,
                         "fingerprints": ctx.input_fingerprints(), "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            V.write_json(PARAM_FILES[name], p)
        b = "-" if o["B"] is None else f"{o['B']:.5f}"
        a = "-" if o["A"] is None else f"{o['A']:.5f}"
        print(f"  final {name:<10} A {a}  B {b}  mix {o['mix']:.5f}  p10(mix) {subs['mix']['p10']}  "
              f"verify diff {verify['max_abs_diff']:.1e}", flush=True)
    st["final"] = final


# ----------------------------------------------------------------------------- main
def missing_prior_steps(step: str, steps_done) -> list:
    """Parameter-changing steps (MUTATING) that precede `step` in STEPS and are not done: `step` must not run
    before them (it would work on a stale or un-searched state)."""
    i = STEPS.index(step)
    return [s for s in STEPS[:i] if s in MUTATING and s not in steps_done]


def write_report_json(ctx: Ctx, st: dict, t_start: float):
    out = {
        "smoke": V.SMOKE, "folds": ctx.folds, "text_score": ctx.variant, "inputs": ctx.info,
        "text_settings": ctx.text_settings, "objective_weights": {"w_gray": ctx.weights[0], "w_pseudo": ctx.weights[1]},
        "block_objective": BLOCK_OBJ, "consensus": ctx.cons, "eo_frozen_to_v1": ctx.freeze_eo,
        "eo_oof_leaky_v1": True, "vlm_oof_leaky": bool(ctx.ts["vlm_oof_leaky"]),
        "n_units": {d: len(ctx.ev.dom_uids[d]) for d in V.DOMAINS}, "array": ctx.ev.array_info,
        "search_space": {d: [s.__dict__ for s in ctx.space[d]] for d in V.DOMAINS},
        "init": st.get("init"), "search": st.get("search_summary"),
        "blocks": {k: {"best_obj": v.get("best_obj"), "base_obj": v.get("base_obj"), "skipped": v.get("skipped")}
                   for k, v in st.get("blocks", {}).items()},
        "refine": st.get("refine"), "select": st.get("select"), "gate": st.get("gate"), "rescue": st.get("rescue"),
        "ablation": st.get("ablation"), "variants": st.get("variants"), "final": st.get("final"),
        "params": {n: st.get(n) for n in VARIANT_NAMES}, "steps_done": st.get("steps_done"),
        "evaluator": {"n_domain_evals": ctx.ev.n_evals, "cache_hits": ctx.ev.n_hits, "workers": ctx.ev.workers},
        "runtime_sec_this_invocation": round(time.time() - t_start, 1),
    }
    V.write_json(SEARCH_JSON, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="recompute the listed steps (search: restart from scratch)")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"unknown steps {bad}; choose from {STEPS}")
    C.seed_everything(int(V.cfg().get("seed", 2026)))
    t_start = time.time()
    ctx = Ctx(args)
    try:
        print(f"[s5v2_search] units {json.dumps({d: len(ctx.ev.dom_uids[d]) for d in V.DOMAINS})}, folds "
              f"{ctx.folds}, text score '{ctx.variant}', array filter {json.dumps(ctx.ev.array_info)}", flush=True)
        st = load_state(ctx, args.force and "search" in steps)
        if args.force:
            st["steps_done"] = [s for s in st["steps_done"] if s not in steps]
        runner = {"search": step_search, "refine": step_refine, "select": step_select, "gate": step_gate,
                  "rescue": step_rescue, "ablate": step_ablate, "variants": step_variants, "final": step_final}
        for step in STEPS:
            if step not in steps:
                continue
            if step in st["steps_done"]:
                print(f"[s5v2_search] step {step} done - skip (use --force)", flush=True)
                continue
            # a step only runs on top of the CURRENT results of every earlier parameter-changing step: after a
            # state reset (inputs changed) or the re-run of an earlier step, `--steps final` alone must not write
            # parameter sets derived from an older / un-searched state
            prior = missing_prior_steps(step, st["steps_done"])
            if prior:
                raise SystemExit(f"[s5v2_search] step {step} needs the earlier steps {prior}, which are not done for "
                                 f"the current inputs (state reset or invalidated by a re-run) - run them first, "
                                 f"e.g. --steps {','.join(prior + [step])}")
            need = {"gate": ["primary"], "rescue": ["primary"], "ablate": ["primary"], "variants": ["primary"],
                    "final": ["primary", "high_prec", "cliff_safe"]}.get(step, [])
            miss = [n for n in need if n not in st]
            if miss:
                raise SystemExit(f"step {step} needs {miss} - run the earlier steps first "
                                 f"(select -> primary, variants -> high_prec / cliff_safe)")
            with V.timed(f"s5v2_search/{step}"):
                runner[step](ctx, st)
            if step in MUTATING:                          # later steps were computed from the old parameters
                later = STEPS[STEPS.index(step) + 1:]
                stale = [s for s in st["steps_done"] if s in later]
                if stale:
                    print(f"[s5v2_search] {step} re-run -> invalidating {stale}", flush=True)
                st["steps_done"] = [s for s in st["steps_done"] if s not in later]
            st["steps_done"].append(step)
            save_state(st)
            write_report_json(ctx, st, t_start)
        write_report_json(ctx, st, t_start)
        missing = [s for s in STEPS if s not in st["steps_done"]]
        if missing:
            print(f"[s5v2_search] steps not done yet: {missing}", flush=True)
    finally:
        ctx.close()
    print(f"[s5v2_search] done in {time.time() - t_start:.0f}s -> {SEARCH_JSON}", flush=True)


if __name__ == "__main__":
    main()
