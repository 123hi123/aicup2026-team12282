# -*- coding: utf-8 -*-
"""Stage 5a (PLAN.md 四 Stage 5.1 + strategy 4): joint OOF calibration of the decision function.

    python src/stage5_search.py                                   # all steps, all 5 folds (resumable)
    python src/stage5_search.py --steps search --iters 400        # only the TPE search
    python src/stage5_search.py --steps ablate,variants,final --force
    AICUP_SMOKE=1 AICUP_PLAN=$HOME/aicup/plan_v1_smoke_s5 python src/stage5_search.py      # smoke (folds 0,1)

Objective = 0.7 * F1_TIoU + 0.3 * F1_TEXT over ALL OOF train images of the chosen folds (both modalities),
computed exactly (fastscore semantics, verified against fastscore + reasonbank.make_sent_score in the final step)
from cached per-image statistics.  F1_TEXT "truths" (the hidden references are unknown; same as stage4_mbr.py):
  exact  = reasonbank S (refs == train sentences of the cause)      robust = S_loo (nearest ref absent)
  blend  = lam*S + (1-lam)*S_loo                                     sub    = refs == random half of the members
  mean3  = mean F1_TEXT over {exact, sub, robust}  (what Stage 4 maximised, criterion mean_f1)   min3 = worst
The objective variant is --text-score, else configs stage5.text_score, else Stage 4's criterion (mean_f1 -> mean3,
min_raw -> min3); lam / sub_frac / sub_draws / seed are taken from Stage 4 (checkpoints/vlm_reason/mbr_params.json,
stage4_common) so the sub-draws are identical to the ones Stage 4 optimised on; every variant is reported.
MBR selections made inside the decision function use Stage 4's lam and cause weights (params.global.mbr_*).
Cliff guard: a parameter set with any hidden cause cluster unmatched in OOF gets objective - 1.

Steps (each resumable; state in cache/scratch/stage5/, Optuna study in cache/scratch/stage5/optuna.db):
  search    TPE (optuna, seeded, multivariate) in alternating per-modality blocks (EO params only change EO images,
            so each trial re-evaluates one modality; the other is served from cache); random search fallback.
  refine    coordinate descent around the best point (+-1 / +-3 grid steps, all categorical values).
  select    robustness: among the top-k guarded parameter sets within select_tol of the best, take the one with
            the best p10 objective over n_subsets random 50 % image subsets (Public/Private-like).
  reason    reason_mode x MBR pool (x MBR lam / Stage-4 cause weights for the MBR modes) on the selected geometry.
  rescue    末端亮點 v2 rescue (PLAN 策略 5.4, IR): grid over (v2_u_zknn_min, v2_u_dself_min, v2_rank_max, v2_min_anom)
            on the selected parameters.  primary gets the best setting only if it improves BOTH the OOF objective and
            the subset p10 (else rescue stays off); cliff_safe always gets one: max matched rare-cluster GT
            (hotspot_1 in G01, hotspot_2, hotspot_3) within cliff_max_loss, ties -> fewer G05..G12 hotspot FPs.
            Also: recovered rare GT / FP cost per setting and a GT-module domain check (gray vs simulated
            pseudo-colour round trip, cache/thermal_v2_train_gt{,_rt}.parquet).
  ablate    each step a-h switched off / replaced (detector-only vs + Stage-3, equal-weight anomaly fusion, no v2
            rescue, MBR vs medoid vs constant hedge).
  variants  conservative (higher t_anom: max anomaly precision at <= cons_max_loss relative objective loss) and
            cliff_safe (v2 rescue on + lower t_anom: max min-cause recall at <= cliff_max_loss loss, + test-time
            guarantee that every cause is emitted on >= cliff_min_per_cause anomalies).
  final     configs/stage5_{best,conservative,cliff_safe}_params.json, OOF predictions + per-image statistics per
            variant (oof/stage5_*), diagnostics/stage5_search.json (everything the report needs).

Config (configs/v1.yaml stage5:, defaults in stage5_engine.S5_DEFAULTS): search_iters, workers, text_score,
text_blend, search_rounds, refine_passes, select_tol, top_k_robust, n_subsets, subset_frac, cons_max_loss,
cliff_max_loss, cliff_min_per_cause, t_anom_step, t_anom_span, cache_entries, v2_fallback, v2_ref_pseudo, v2_grid,
v2_primary_checks.
Anomaly score = searched weighted fusion of f_anom_seg, f_anom_obb, p_anom_convnext, p_anom_swin per modality (anom_w,
w_anom_seg, w_cls_convnext; stage5_decide.anom_weights) - no hard z override (PLAN 策略 3).
Scoring is fastscore (exact platform semantics), not work/score.py which PLAN.md names: work/score.py over-estimates
precision slightly on merged boxes (SCHEMAS.md).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import fastscore  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage5_decide as D  # noqa: E402
import stage5_engine as E  # noqa: E402

STEPS = ("search", "refine", "select", "reason", "rescue", "ablate", "variants", "final")
MUTATING = ("search", "refine", "select", "reason", "rescue", "variants")   # re-running one invalidates later steps
STATE_VERSION = 2                     # bump when the decision function / state layout changes (resets the search)
S5DIR = common.SCRATCH / "stage5"
STATE_PATH = S5DIR / "search_state.json"
EVALS_PATH = S5DIR / "evals.jsonl"
STUDY_DB = S5DIR / "optuna.db"
SEARCH_JSON = common.DIAG / "stage5_search.json"
PARAM_FILES = {"primary": common.CONFIGS / "stage5_best_params.json",
               "conservative": common.CONFIGS / "stage5_conservative_params.json",
               "cliff_safe": common.CONFIGS / "stage5_cliff_safe_params.json"}
VARIANT_NAMES = tuple(PARAM_FILES)


# ----------------------------------------------------------------------------- search space
@dataclass(frozen=True)
class Spec:
    name: str
    kind: str                    # 'f' (float on a grid) | 'c' (categorical)
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.05
    choices: tuple = ()
    line: bool = False           # refine: also try a coarse full-range line search (key thresholds)

    def snap(self, v):
        if self.kind == "c":
            return v if v in self.choices else self.choices[0]
        v = min(max(float(v), self.lo), self.hi)
        return round(self.lo + round((v - self.lo) / self.step) * self.step, 6)

    def neighbours(self, v) -> list:
        if self.kind == "c":
            return [c for c in self.choices if c != v]
        out = {self.snap(v + d * self.step) for d in (-3, -1, 1, 3)}
        if self.line:
            out |= {self.snap(x) for x in np.linspace(self.lo, self.hi, 11)}
        out.discard(self.snap(v))
        return sorted(out)


def space(mod: str, have_cls: bool, have_lr: bool, have_cls_arch: bool = False) -> list:
    sp = ([Spec("score_mode", "c", choices=("weighted", "learned")), Spec("anom_mode", "c", choices=("auto", "fused"))]
          if have_lr else [])
    sp += [Spec("w_panel_seg", "f"), Spec("w_panel_obb", "f"), Spec("w_vote", "f"), Spec("w_max_panel", "f"),
           Spec("w_anom_seg", "f")]
    if have_cls:
        sp.append(Spec("anom_w", "f", line=True))
        if have_cls_arch:
            sp.append(Spec("w_cls_convnext", "f"))
    sp += [Spec("t_keep", "f", 0.02, 0.7, 0.01, line=True), Spec("t_mask", "f", 0.0, 0.9, 0.05, line=True),
           Spec("t_nms", "f", 0.3, 0.8, 0.05), Spec("t_contain", "f", 0.5, 0.95, 0.05),
           Spec("t_union", "f", 0.6, 1.0, 0.05),
           Spec("snap", "c", choices=(True, False)), Spec("snap_cov", "f", 0.6, 0.98, 0.02),
           Spec("snap_min_iou", "f", 0.5, 0.9, 0.05),
           Spec("recover", "c", choices=(True, False)), Spec("rec_cov", "f", 0.8, 0.99, 0.01),
           Spec("rec_min_area_rel", "f", 0.2, 1.0, 0.05, line=True), Spec("rec_fill", "f", 0.4, 0.85, 0.05),
           Spec("rec_split", "c", choices=(False, True)),
           Spec("off_px", "f", -0.5, 3.0 if mod == "EO" else 2.5, 0.1, line=True),
           Spec("off_rel", "f", 0.0, 0.03, 0.0025), Spec("off_mask_px", "f", -0.5, 2.0, 0.1, line=True),
           Spec("t_anom", "f", 0.05, 0.95, 0.01, line=True), Spec("t_excl", "f", 0.1, 0.6, 0.05)]
    return sp


# ----------------------------------------------------------------------------- context
class Ctx:
    """Loaded OOF data + evaluator + bookkeeping shared by all steps."""

    def __init__(self, args):
        self.args = args
        self.s5 = E.s5()
        self.seed = int(common.cfg().get("seed", 2026))
        self.variant = args.text_score or E.text_variant()
        self.folds = args.folds
        stems = E.train_stems(self.folds)
        self.keys = E.keys_for("train", stems)
        with common.timed("stage5_search/load"):
            self.df, self.info = E.load_split("train", self.keys, workers=args.workers or int(self.s5["workers"]))
            self.cands = E.cands_by_key(self.df)
            gt_all = rb.gt_with_causes(common.load_gt())
            self.gt = {k: gt_all[k] for k in self.keys}
            reasons = self.df["rsn_reason"].dropna().unique().tolist() if "rsn_reason" in self.df.columns else []
            self.s4m = E.stage4_mbr_settings()
            lam = self.s5.get("text_blend")
            lam_src = "configs stage5.text_blend"
            if lam is None:
                lam, lam_src = self.s4m.get("lam"), f"stage 4 ({self.s4m['source']})"
            if lam is None:
                lam, lam_src = 0.5, "default 0.5 (stage 4 mbr_params.json missing)"
            self.text_lam = float(lam)
            self.tabs, self.cids, tmeta = E.build_text_tables(
                reasons, blend=self.text_lam, sub_frac=float(self.s4m["sub_frac"]),
                sub_draws=int(self.s4m["sub_draws"]), seed=self.seed)
            self.text_settings = {"objective_variant": self.variant, "blend_lam": self.text_lam,
                                  "blend_lam_source": lam_src, **tmeta,
                                  "stage4": {k: v for k, v in self.s4m.items()},
                                  "mbr_in_decide": {"blend": self.s4m.get("lam"),
                                                    "cause_weights": self.s4m.get("cause_weights"),
                                                    "pool": self.s4m.get("pool") or "all"}}
        self.info["n_keys"] = len(self.keys)
        self.info["n_keys_without_cand"] = sum(k not in self.cands for k in self.keys)
        self.have_cls = self.info["has_cls"]
        self.lr, self.lr_info = {}, {}
        with common.timed("stage5_search/fit_lr"):
            for m in common.MODS:
                models, inf = E.fit_lr_models(self.df, m, self.seed)
                self.lr_info[m] = inf
                if models:
                    self.lr[m] = models
        self.have_lr = all(m in self.lr for m in common.MODS)
        self.have_cls_arch = bool(self.info.get("has_cls_arch"))
        self.have_v2 = bool(self.info.get("has_v2"))
        self.space = {m: space(m, self.have_cls, self.have_lr, self.have_cls_arch) for m in common.MODS}
        self.ev = E.Evaluator(self.keys, self.cands, self.gt, self.tabs, self.cids,
                              workers=args.workers or int(self.s5["workers"]),
                              cache_entries=int(self.s5["cache_entries"]))
        self.n_eval = 0
        S5DIR.mkdir(parents=True, exist_ok=True)
        self._evals = open(EVALS_PATH, "a", encoding="utf-8")

    def fingerprint(self) -> str:
        P = E.table_paths("train")
        parts = [f"v{STATE_VERSION}", json.dumps(self.folds), self.variant, str(common.SMOKE),
                 json.dumps(self.text_settings, sort_keys=True, default=common._json_default),
                 json.dumps({k: self.info.get(k) for k in ("v2_source", "v2_ref_pseudo", "has_cls_arch")}),
                 json.dumps(self.s5.get("v2_grid"), sort_keys=True)]
        v2_refs = [common.CACHE / "thermal_v2_ecdf.json", common.CACHE / "thermal_v2_train_gt_rt.parquet"]
        for p in list(P.values()) + v2_refs:
            parts.append(f"{p}:{p.stat().st_mtime_ns if p.exists() else 0}")
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]

    def default_reason_mode(self) -> str:
        if self.info["has_rsn"]:
            return "stage4"
        return "stage3_mbr" if self.info["has_cls_causes"] else "const_prior"

    def reason_modes(self) -> list:
        modes = []
        if self.info["has_rsn"]:
            modes += ["stage4", "mbr4"]
        if self.info["has_cls_causes"]:
            modes.append("stage3_mbr")
        return modes + ["medoid_argmax", "const_prior", "const_harmonic"]

    def base_params(self) -> dict:
        p = D.default_params()
        p["global"]["reason_mode"] = self.default_reason_mode()
        mb = self.text_settings["mbr_in_decide"]            # MBR selections scored exactly like Stage 4
        p["global"].update(mbr_blend=mb["blend"], mbr_cause_weights=mb["cause_weights"],
                           mbr_pool=mb["pool"] if mb["pool"] in ("all", "train") else "all")
        p["lr"] = copy.deepcopy(self.lr)
        for m in common.MODS:
            if not self.have_cls:
                p[m]["use_cls"] = False
            for s in self.space[m]:                       # defaults on the search grid
                p[m][s.name] = s.snap(p[m][s.name])
        return p

    def score(self, params: dict, tag: str = ""):
        res = self.ev.evaluate(params)
        s = E.summarize(res, None, self.variant, self.cids)
        s["obj_g"] = s["objective"] - (0.0 if s["guard_ok"] else 1.0)
        self.n_eval += 1
        self._evals.write(json.dumps({"i": self.n_eval, "tag": tag, "obj": s["objective"], "obj_g": s["obj_g"],
                                      "tiou": s["F1_TIoU"], "text": s["F1_TEXT"], "guard": s["guard_ok"],
                                      "params": params}, default=common._json_default) + "\n")
        self._evals.flush()
        return s, res

    def subsets(self, res) -> dict:
        return E.subset_stats(res, self.variant, int(self.s5["n_subsets"]), float(self.s5["subset_frac"]),
                              self.seed)

    def close(self):
        self.ev.close()
        self._evals.close()


# ----------------------------------------------------------------------------- state
def load_state(ctx: Ctx, force_all: bool) -> dict:
    fp = ctx.fingerprint()
    st = common.read_json(STATE_PATH) if STATE_PATH.exists() else None
    if st is not None and (force_all or st.get("fingerprint") != fp):
        why = "--force search" if force_all else "inputs changed (folds / tables / text score)"
        print(f"[stage5] resetting search state: {why}")
        st = None
    if st is None:
        for p in (STUDY_DB, EVALS_PATH):
            if p.exists():
                p.unlink()
        ctx._evals.close()
        ctx._evals = open(EVALS_PATH, "a", encoding="utf-8")
        base = ctx.base_params()
        s, _ = ctx.score(base, "init")
        st = {"fingerprint": fp, "steps_done": [], "best": base, "best_obj": s["obj_g"],
              "init": E.compact(s), "blocks": {}}
        save_state(st)
    return st


def save_state(st: dict):
    E.write_json_atomic(STATE_PATH, st)


def read_evals() -> list:
    if not EVALS_PATH.exists():
        return []
    out = []
    with open(EVALS_PATH, encoding="utf-8") as f:
        for ln in f:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass                                    # torn last line after a kill
    return out


def set_mod(params: dict, mod: str, **kv) -> dict:
    p = copy.deepcopy(params)
    p.setdefault(mod, {}).update(kv)
    return p


def set_both(params: dict, **kv) -> dict:
    p = copy.deepcopy(params)
    for m in common.MODS:
        p.setdefault(m, {}).update(kv)
    return p


def set_global(params: dict, **kv) -> dict:
    p = copy.deepcopy(params)
    p.setdefault("global", {}).update(kv)
    return p


# ----------------------------------------------------------------------------- step: search
def _optuna():
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
        return optuna
    except ImportError:
        return None


def _block_optuna(optuna, ctx: Ctx, name: str, base: dict, mod: str, n_trials: int, seed: int, warm: list):
    # static search space (no conditional parameters) -> multivariate TPE never falls back to independent sampling
    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=max(5, n_trials // 5))
    study = optuna.create_study(study_name=name, storage=f"sqlite:///{STUDY_DB}", direction="maximize",
                                sampler=sampler, load_if_exists=True)
    sp = ctx.space[mod]
    if not study.trials:
        for w in [base] + warm:
            study.enqueue_trial({s.name: s.snap(D.resolve_params(w, mod)[s.name]) for s in sp},
                                skip_if_exists=True)

    def objective(trial):
        p = copy.deepcopy(base)
        for s in sp:
            p[mod][s.name] = (trial.suggest_categorical(s.name, list(s.choices)) if s.kind == "c"
                              else trial.suggest_float(s.name, s.lo, s.hi, step=s.step))
            if s.kind == "f":
                p[mod][s.name] = round(p[mod][s.name], 6)
        sc, _ = ctx.score(p, name)
        trial.set_user_attr("params", json.dumps(p, default=common._json_default))
        for k in ("objective", "F1_TIoU", "F1_TEXT", "guard_ok"):
            trial.set_user_attr(k, sc[k])
        return sc["obj_g"]

    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if n_trials - done > 0:
        study.optimize(objective, n_trials=n_trials - done, gc_after_trial=False, show_progress_bar=False)
    ok = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    ok.sort(key=lambda t: -t.value)
    return [(json.loads(t.user_attrs["params"]), t.value) for t in ok]


def _block_random(ctx: Ctx, name: str, base: dict, mod: str, n_trials: int, seed: int, warm: list):
    rng = np.random.default_rng(seed)
    out = []
    starts = [base] + warm
    for i in range(n_trials):
        if i < len(starts):
            p = copy.deepcopy(base)
            p[mod].update({s.name: s.snap(D.resolve_params(starts[i], mod)[s.name]) for s in ctx.space[mod]})
        else:
            p = copy.deepcopy(base)
            for s in ctx.space[mod]:
                if s.kind == "c":
                    p[mod][s.name] = s.choices[int(rng.integers(len(s.choices)))]
                else:
                    n = int(round((s.hi - s.lo) / s.step))
                    p[mod][s.name] = s.snap(s.lo + int(rng.integers(n + 1)) * s.step)
        sc, _ = ctx.score(p, name)
        out.append((p, sc["obj_g"]))
    out.sort(key=lambda t: -t[1])
    return out


def step_search(ctx: Ctx, st: dict):
    optuna = _optuna()
    st["search_engine"] = "optuna-tpe" if optuna else "random"
    total = int(ctx.args.iters or ctx.s5["search_iters"])
    rounds = max(1, int(ctx.s5["search_rounds"]))
    blocks = [(r, m) for r in range(rounds) for m in common.MODS]
    per = max(4, total // len(blocks))
    t0 = time.time()
    for r, m in blocks:
        name = f"r{r}_{m}"
        b = st["blocks"].setdefault(name, {})
        if b.get("done"):
            continue
        if "base" not in b:
            b["base"] = copy.deepcopy(st["best"])
            prev = st["blocks"].get(f"r{r - 1}_{m}", {})
            b["warm"] = prev.get("top", [])
            save_state(st)
        seed = ctx.seed + 7919 * (r + 1) + (0 if m == "EO" else 104729)
        with common.timed(f"stage5_search/search/{name} ({per} trials)"):
            if optuna:
                ranked = _block_optuna(optuna, ctx, name, b["base"], m, per, seed, b.get("warm", []))
            else:
                ranked = _block_random(ctx, name, b["base"], m, per, seed, b.get("warm", []))
        b["top"] = [p for p, _ in ranked[:5]]
        b["best_obj"] = ranked[0][1]
        b["done"] = True
        if ranked[0][1] > st["best_obj"]:
            st["best"], st["best_obj"] = ranked[0][0], ranked[0][1]
        print(f"  block {name}: best {ranked[0][1]:.5f}  overall {st['best_obj']:.5f}", flush=True)
        save_state(st)
    st["search_summary"] = {"engine": st["search_engine"], "trials_per_block": per, "blocks": len(blocks),
                            "best_obj": st["best_obj"], "sec": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------- step: refine
def step_refine(ctx: Ctx, st: dict):
    best = copy.deepcopy(st["best"])
    s, _ = ctx.score(best, "refine")
    best_obj = s["obj_g"]
    hist = []
    for ps in range(max(0, int(ctx.s5["refine_passes"]))):
        improved = False
        for m in common.MODS:
            for sp in ctx.space[m]:
                cur = D.resolve_params(best, m)[sp.name]
                scored = []
                for v in sp.neighbours(cur):
                    sc, _ = ctx.score(set_mod(best, m, **{sp.name: v}), "refine")
                    scored.append((sc["obj_g"], v))
                if scored:
                    o, v = max(scored, key=lambda t: t[0])
                    if o > best_obj + 1e-6:
                        hist.append({"pass": ps, "mod": m, "param": sp.name, "from": cur, "to": v,
                                     "obj": round(o, 6), "gain": round(o - best_obj, 6)})
                        best, best_obj, improved = set_mod(best, m, **{sp.name: v}), o, True
        if not improved:
            break
    st["refine"] = {"history": hist, "start_obj": st["best_obj"], "end_obj": best_obj}
    if best_obj >= st["best_obj"]:
        st["best"], st["best_obj"] = best, best_obj


# ----------------------------------------------------------------------------- step: select
def step_select(ctx: Ctx, st: dict):
    rows = {}
    for r in read_evals():
        tag = str(r.get("tag", ""))
        # only parameter sets proposed by the search itself (TPE blocks r{k}_{MOD} / coordinate descent); ablation /
        # reason / variant rows of an earlier invocation are deliberately degraded settings
        if not (tag == "refine" or re.fullmatch(r"r\d+_(EO|IR)", tag)) or not r.get("guard"):
            continue
        sig = json.dumps(r["params"], sort_keys=True, default=common._json_default)
        if sig not in rows or r["obj_g"] > rows[sig]["obj_g"]:
            rows[sig] = r
    best_sig = json.dumps(st["best"], sort_keys=True, default=common._json_default)
    ranked = sorted(rows.values(), key=lambda r: -r["obj_g"])[: int(ctx.s5["top_k_robust"])]
    if best_sig not in {json.dumps(r["params"], sort_keys=True, default=common._json_default) for r in ranked}:
        ranked.insert(0, {"params": st["best"], "obj_g": st["best_obj"]})
    table = []
    for i, r in enumerate(ranked):
        s, res = ctx.score(r["params"], "select")
        sub = ctx.subsets(res)
        table.append({"rank": i, "objective": s["objective"], "guard_ok": s["guard_ok"], "F1_TIoU": s["F1_TIoU"],
                      "F1_TEXT": s["F1_TEXT"], "subset_mean": sub["mean"], "subset_p10": sub["p10"],
                      "subset_min": sub["min"], "subset_std": sub["std"], "params": r["params"]})
    top = max(t["objective"] for t in table if t["guard_ok"]) if any(t["guard_ok"] for t in table) \
        else max(t["objective"] for t in table)
    tol = float(ctx.s5["select_tol"])
    elig = [t for t in table if t["objective"] >= top - tol and (t["guard_ok"] or not any(x["guard_ok"] for x in table))]
    choice = max(elig, key=lambda t: (t["subset_p10"], t["objective"]))
    st["primary"] = copy.deepcopy(choice["params"])
    st["select"] = {"tol": tol, "chosen_rank": choice["rank"],
                    "table": [{k: v for k, v in t.items() if k != "params"} for t in table]}
    print(f"  select: rank {choice['rank']} objective {choice['objective']:.5f} p10 {choice['subset_p10']:.5f}")


# ----------------------------------------------------------------------------- step: reason
MBR_MODES = ("mbr4", "stage3_mbr", "const_prior", "const_harmonic")   # modes whose sentence depends on lam / weights


def reason_grid(ctx: Ctx, p0: dict) -> list:
    """[(reason_mode, mbr_pool, mbr_blend, cause-weights tag)] to compare on the selected geometry.  MBR modes also
    try lam in {Stage 4's, S (None), 0.5, S_loo (0)} and, when Stage 4 produced them, with / without its weights."""
    g = D.resolve_params(p0, "EO")
    lams = list(dict.fromkeys([g["mbr_blend"], None, 0.5, 0.0]))
    cws = ["stage4", None] if g["mbr_cause_weights"] else [None]
    out = []
    for mode in ctx.reason_modes():
        for pool in ("all", "train"):
            if mode not in MBR_MODES:
                out.append((mode, pool, g["mbr_blend"], "stage4" if g["mbr_cause_weights"] else None))
                continue
            for lam in lams:
                for cw in (cws if mode in ("mbr4", "stage3_mbr", "const_prior") else [cws[0]]):
                    out.append((mode, pool, lam, cw))
    return out


def step_reason(ctx: Ctx, st: dict):
    p0 = st.get("primary") or st["best"]
    g = D.resolve_params(p0, "EO")
    cw0 = g["mbr_cause_weights"]
    cur = (g["reason_mode"], g["mbr_pool"], g["mbr_blend"], "stage4" if cw0 else None)
    rows = []
    for mode, pool, lam, cw in reason_grid(ctx, p0):
        p = set_global(p0, reason_mode=mode, mbr_pool=pool, mbr_blend=lam,
                       mbr_cause_weights=cw0 if cw == "stage4" else None)
        s, res = ctx.score(p, "reason")
        other = {v: E.summarize(res, None, v, ctx.cids)["F1_TEXT"] for v in E.VARIANTS}
        rows.append({"reason_mode": mode, "mbr_pool": pool, "mbr_blend": lam, "cause_weights": cw,
                     "objective": s["objective"], "F1_TEXT": s["F1_TEXT"],
                     "F1_TEXT_by_variant": other, "raw": s["raw"], "guard_ok": s["guard_ok"],
                     "per_cause_mean_s": {c: d["mean_s"] for c, d in s["per_cause"].items()},
                     "subset_p10": ctx.subsets(res)["p10"], "current": (mode, pool, lam, cw) == cur})
    # ties (the text score saturates easily) keep the current / Stage-4 setting
    best = max(rows, key=lambda r: (r["guard_ok"], round(r["objective"], 6), r["current"], r["subset_p10"]))
    st["primary"] = set_global(p0, reason_mode=best["reason_mode"], mbr_pool=best["mbr_pool"],
                               mbr_blend=best["mbr_blend"],
                               mbr_cause_weights=cw0 if best["cause_weights"] == "stage4" else None)
    st["reason"] = {"table": rows, "chosen": [best["reason_mode"], best["mbr_pool"], best["mbr_blend"],
                                              best["cause_weights"]]}
    print(f"  reason: {best['reason_mode']}/{best['mbr_pool']}/lam={best['mbr_blend']}/cw={best['cause_weights']}"
          f"  objective {best['objective']:.5f}")


# ----------------------------------------------------------------------------- step: rescue (末端亮點 v2)
RESCUE_KEYS = ("v2_u_zknn_min", "v2_u_dself_min", "v2_rank_max", "v2_min_anom")


def rescue_setting(params: dict) -> dict | None:
    """The IR rescue setting of a parameter set (None = rescue off)."""
    r = D.resolve_params(params, "IR")
    return {k: r[k] for k in RESCUE_KEYS} if r["v2_rescue"] else None


def with_rescue(params: dict, setting: dict | None) -> dict:
    if not setting:
        return set_mod(params, "IR", v2_rescue=False)
    return set_mod(params, "IR", v2_rescue=True, **{k: setting[k] for k in RESCUE_KEYS})


def rescue_effect(ctx: Ctx, p_on: dict, p_off: dict | None = None) -> dict:
    """Per-object / per-GT effect of the v2 rescue of p_on vs the same parameters with rescue off: rescued objects
    (TP = IoU>=0.5 greedy match to a hotspot GT, as for F1_TEXT; FP otherwise) by group, rare-cluster GT recovered /
    lost (matched with vs without rescue), and the hotspot predictions it adds in the pure-normal groups G05..G12."""
    import collections
    p_off = p_off or with_rescue(p_on, None)
    keys = ctx.ev.mod_keys["IR"]
    if not keys:
        return {}
    on, off = ctx.ev.predict(p_on, mods=("IR",)), ctx.ev.predict(p_off, mods=("IR",))
    grp = common.groups()
    rare = {c + ("@" + "+".join(g) if g else ""): (c, g) for c, g in E.V2_RARE}
    rows = {n: {"n_gt": 0, "matched_off": 0, "matched_on": 0, "recovered": 0, "lost": 0}
            for n in list(rare) + ["all_hotspot"]}
    tp_g, fp_g, by_cause = collections.Counter(), collections.Counter(), collections.Counter()
    n_resc = 0
    for k in keys:
        g, gt = grp[E.stem_of(k)], ctx.gt[k]
        objs, metas = on[k]
        m_on = {pi: gi for gi, pi, _ in fastscore.match_anomalies(objs, gt)}
        g_on = set(m_on.values())
        g_off = {gi for gi, _, _ in fastscore.match_anomalies(off[k][0], gt)}
        for j, m in enumerate(metas):
            if m.get("rescued"):
                n_resc += 1
                if j in m_on:
                    tp_g[g] += 1
                    by_cause[gt[m_on[j]].get("cause")] += 1
                else:
                    fp_g[g] += 1
        for gi, o in enumerate(gt):
            if o.get("label") != "hotspot":
                continue
            names = ["all_hotspot"] + [n for n, (c, gs) in rare.items()
                                       if o.get("cause") == c and (gs is None or g in gs)]
            for n in names:
                r = rows[n]
                r["n_gt"] += 1
                r["matched_off"] += gi in g_off
                r["matched_on"] += gi in g_on
                r["recovered"] += (gi in g_on) and (gi not in g_off)
                r["lost"] += (gi in g_off) and (gi not in g_on)
    so, _ = ctx.score(p_on, "rescue_effect")
    sf, _ = ctx.score(p_off, "rescue_effect")
    return {"setting": rescue_setting(p_on), "n_rescued": n_resc, "rescued_tp": int(sum(tp_g.values())),
            "rescued_fp": int(sum(fp_g.values())), "tp_by_group": dict(sorted(tp_g.items())),
            "fp_by_group": dict(sorted(fp_g.items())), "tp_by_cause": dict(sorted(by_cause.items())),
            "fp_G05_G12": int(sum(fp_g[g] for g in E.NORMAL_GROUPS)), "gt": rows,
            "rare_recovered": int(sum(rows[n]["recovered"] for n in rare)),
            "objective_on": so["objective"], "objective_off": sf["objective"],
            "delta_objective": so["objective"] - sf["objective"],
            "delta_F1_hotspot": so["per_class"]["hotspot"]["F1_c"] - sf["per_class"]["hotspot"]["F1_c"],
            "delta_F1_TEXT": so["F1_TEXT"] - sf["F1_TEXT"], "guard_on": so["guard_ok"]}


def step_rescue(ctx: Ctx, st: dict):
    p0 = st["primary"]
    p_off = with_rescue(p0, None)
    if not ctx.have_v2:
        st["primary"] = p_off
        st["rescue"] = {"skipped": "no 末端亮點 v2 columns (Stage 3 table and fallback both unavailable)"}
        print("  rescue: skipped (no v2 columns)")
        return
    grp = common.groups()
    s0, res0 = ctx.score(p_off, "rescue")
    sub0 = ctx.subsets(res0)
    rare0, fp0 = E.rare_counts(res0["IR"], ctx.cids, grp)
    t_ir = D.resolve_params(p0, "IR")["t_anom"]
    G = ctx.s5["v2_grid"]
    rows = []
    n_pts = len(G["u_zknn"]) * len(G["u_dself"]) * len(G["rank_max"]) * len(G["min_anom"])
    with common.timed(f"stage5_search/rescue/grid ({n_pts} pts)"):
        for uz in G["u_zknn"]:
            for ud in G["u_dself"]:
                for rk in G["rank_max"]:
                    for ma in G["min_anom"]:
                        if float(ma) >= t_ir:                 # floor above t_anom: the rule can never fire
                            continue
                        setting = {"v2_u_zknn_min": float(uz), "v2_u_dself_min": float(ud),
                                   "v2_rank_max": int(rk), "v2_min_anom": float(ma)}
                        s, res = ctx.score(with_rescue(p0, setting), "rescue")
                        rare, fp = E.rare_counts(res["IR"], ctx.cids, grp)
                        rows.append({"setting": setting, "objective": s["objective"], "guard_ok": s["guard_ok"],
                                     "F1_TIoU": s["F1_TIoU"], "F1_TEXT": s["F1_TEXT"],
                                     "F1_hotspot": s["per_class"]["hotspot"]["F1_c"],
                                     "n_pred_hotspot": s["per_class"]["hotspot"]["n_pred"],
                                     "rare_matched": int(sum(v["matched"] for v in rare.values())), "rare": rare,
                                     "fp_G05_G12": fp, "min_cause_recall": s["min_cause_recall"]})
    base = {"objective": s0["objective"], "guard_ok": s0["guard_ok"], "subset_p10": sub0["p10"],
            "F1_hotspot": s0["per_class"]["hotspot"]["F1_c"], "n_pred_hotspot": s0["per_class"]["hotspot"]["n_pred"],
            "rare": rare0, "rare_matched": int(sum(v["matched"] for v in rare0.values())), "fp_G05_G12": fp0}
    ok = [r for r in rows if r["guard_ok"] or not s0["guard_ok"]]
    ranked = sorted(ok, key=lambda r: (-r["objective"], r["fp_G05_G12"]))
    best = ranked[0] if ranked else None
    # primary: rescue only if it improves BOTH the OOF objective and the Public/Private-like subset p10
    pick, checked = None, []
    for r in ranked[: int(ctx.s5["v2_primary_checks"])]:
        if r["objective"] <= s0["objective"] + 1e-6:
            break
        sub = ctx.subsets(ctx.ev.evaluate(with_rescue(p0, r["setting"])))
        r["subset_p10"] = sub["p10"]
        checked.append({"setting": r["setting"], "objective": r["objective"], "subset_p10": sub["p10"]})
        if sub["p10"] > sub0["p10"] + 1e-9:
            pick = r
            break
    # cliff_safe: always on; max matched rare-cluster GT within cliff_max_loss of the objective
    lim = s0["objective"] * (1 - float(ctx.s5["cliff_max_loss"]))
    feas = [r for r in rows if r["guard_ok"] and r["objective"] >= lim]
    # full ties (e.g. no rare GT recoverable on OOF): the setting that fires least = least unvalidated test behaviour
    cliff = (max(feas, key=lambda r: (r["rare_matched"], -r["fp_G05_G12"], r["objective"], -r["n_pred_hotspot"]))
             if feas else (best or (rows[0] if rows else None)))
    st["primary"] = with_rescue(p0, pick["setting"] if pick else None)
    out = {"base": base, "n_grid": len(rows), "grid": G, "t_anom_IR": t_ir,
           "best": {k: best[k] for k in ("setting", "objective", "rare_matched", "fp_G05_G12")} if best else None,
           "primary": {"enabled": pick is not None, "setting": pick["setting"] if pick else None,
                       "delta_objective": (pick["objective"] - s0["objective"]) if pick else None,
                       "delta_subset_p10": (pick["subset_p10"] - sub0["p10"]) if pick else None,
                       "checked": checked,
                       "why": ("objective and subset p10 both improve" if pick else
                               "no grid setting improves the objective" if not checked else
                               "objective improves but subset p10 does not")},
           "cliff": ({"setting": cliff["setting"], "objective": cliff["objective"], "feasible": bool(feas),
                      "rare_matched": cliff["rare_matched"], "fp_G05_G12": cliff["fp_G05_G12"],
                      "max_rel_loss": float(ctx.s5["cliff_max_loss"])} if cliff else None),
           "table": [{**r["setting"], **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()
                                         if k not in ("setting", "rare")},
                      **{f"rare_{n}": v["matched"] for n, v in r["rare"].items()}} for r in rows]}
    with common.timed("stage5_search/rescue/effects"):
        eff = {}
        if best:
            eff["best"] = rescue_effect(ctx, with_rescue(p0, best["setting"]), p_off)
        if cliff:
            eff["cliff"] = rescue_effect(ctx, with_rescue(p0, cliff["setting"]), p_off)
        out["effect"] = eff
        refs = E.v2_references(str(ctx.s5.get("v2_ref_pseudo") or "rt"))
        out["gt_domain_check"] = {n: E.v2_gt_domain_check(s, refs) for n, s in
                                  (("best", best and best["setting"]), ("cliff", cliff and cliff["setting"])) if s}
    st["rescue"] = out
    b, c = out["primary"], out["cliff"] or {}
    bo = f"{best['objective']:.5f}" if best else "-"
    print(f"  rescue: base {s0['objective']:.5f} p10 {sub0['p10']:.5f}; best grid {bo}; "
          f"primary {'ON ' + json.dumps(b['setting']) if b['enabled'] else 'off'} ({b['why']}); "
          f"cliff {json.dumps(c.get('setting'))} rare matched {c.get('rare_matched')} (base {base['rare_matched']}) "
          f"G05-G12 FP {c.get('fp_G05_G12')} (base {fp0})", flush=True)


# ----------------------------------------------------------------------------- step: ablate
def ablations(ctx: Ctx, p0: dict, st: dict | None = None) -> list:
    r = {m: D.resolve_params(p0, m) for m in common.MODS}
    out = [("full", "primary parameters (all steps on)", p0),
           ("a_max_scores", "a) raw max-confidence scores (no weighted/learned combo)", set_both(p0, score_mode="max")),
           ("a_equal_anom_fusion", "a) equal-weight anomaly fusion (seg / obb / ConvNeXt / Swin = 0.25 each; "
            "detector-only: seg / obb = 0.5)",
            set_both(p0, anom_mode="fused", anom_w=0.5, w_anom_seg=0.5, w_cls_convnext=0.5))]
    if any(r[m]["score_mode"] == "learned" for m in common.MODS):
        out.append(("a_weighted_scores", "a) weighted combo instead of learned", set_both(p0, score_mode="weighted")))
    elif ctx.have_lr:
        out.append(("a_learned_scores", "a) learned (logistic) scores instead of weighted",
                    set_both(p0, score_mode="learned")))
    if ctx.have_cls:
        out += [("a_detector_only", "a) detector-only anomaly score (no Stage-3 crop classifier)",
                 set_both(p0, use_cls=False)),
                ("a_stage3_only", "a) Stage-3 p_anom only as anomaly score",
                 set_both(p0, use_cls=True, score_mode="weighted", anom_w=1.0))]
    out += [("b_keep_off", "b) no score threshold (every Stage-2 candidate kept)", set_both(p0, keep=False)),
            ("b_mask_filter_off", "b) black-background (mask_frac) filter off", set_both(p0, mask_filter=False)),
            ("c_nms_off", "c) polygon NMS + containment off", set_both(p0, nms=False)),
            ("c_union_off", "c) union-cover suppression off", set_both(p0, union_cover=False)),
            ("c_dedup_off", "c) all duplicate suppression off", set_both(p0, nms=False, union_cover=False)),
            ("d_snap_off", "d) mask snapping off", set_both(p0, snap=False)),
            ("e_recover_off", "e) uncovered-foreground recovery off", set_both(p0, recover=False)),
            ("e_split_toggle", "e) recovery strip-splitting toggled",
             set_mod(set_mod(p0, "EO", rec_split=not r["EO"]["rec_split"]), "IR", rec_split=not r["IR"]["rec_split"])),
            ("f_dilate_off", "f) outward dilation off", set_both(p0, dilate=False)),
            ("g_mutex_off", "g) mutual exclusion off (anomalies also emitted as solar_panel)",
             set_both(p0, mutex=False)),
            ("clip_off", "output clipping to the image frame off", set_global(p0, clip_to_image=False))]
    if ctx.have_v2:
        rs = (st or {}).get("rescue") or {}
        out.append(("g2_no_v2_rescue", "g') no 末端亮點 v2 rescue", with_rescue(p0, None)))
        for tag, desc in (("best", "best-objective grid setting"), ("cliff", "cliff_safe setting")):
            setting = (rs.get(tag) or {}).get("setting")
            if setting and setting != rescue_setting(p0):
                out.append((f"g2_v2_rescue_{tag}", f"g') v2 rescue on ({desc})", with_rescue(p0, setting)))
    for mode in ctx.reason_modes():
        desc = {"stage4": "Stage-4 MBR sentence", "mbr4": "MBR re-run on Stage-4 fused cause probs",
                "stage3_mbr": "MBR on Stage-3 cause probs", "medoid_argmax": "medoid of argmax cause",
                "const_prior": "constant hedge (MBR under label prior)",
                "const_harmonic": "constant hedge (max harmonic mean)"}[mode]
        out.append((f"h_{mode}", f"h) reason = {desc}", set_global(p0, reason_mode=mode)))
    return out


def step_ablate(ctx: Ctx, st: dict):
    p0 = st["primary"]
    rows, base = [], None
    for aid, desc, p in ablations(ctx, p0, st):
        s, res = ctx.score(p, "ablate")
        if base is None:
            base = s["objective"]
        sub = ctx.subsets(res)
        rows.append({"id": aid, "desc": desc, "objective": s["objective"], "delta": s["objective"] - base,
                     "F1_TIoU": s["F1_TIoU"], "F1_TEXT": s["F1_TEXT"],
                     "F1_TEXT_robust": E.summarize(res, None, "robust", ctx.cids)["F1_TEXT"],
                     "F1_c": {c: s["per_class"][c]["F1_c"] for c in fastscore.CLASSES},
                     "n_pred": {c: s["per_class"][c]["n_pred"] for c in fastscore.CLASSES},
                     "guard_ok": s["guard_ok"], "subset_p10": sub["p10"]})
        print(f"  ablate {aid:<20} {s['objective']:.5f} ({s['objective'] - base:+.5f})", flush=True)
    st["ablation"] = rows


# ----------------------------------------------------------------------------- step: variants
def _grid(t0: float, step: float, span: float, up: bool) -> list:
    n = int(round(span / step))
    vals = [t0 + (i if up else -i) * step for i in range(n + 1)]
    return sorted({round(min(0.99, max(0.01, v)), 4) for v in vals})


def step_variants(ctx: Ctx, st: dict):
    """conservative / cliff_safe = primary with another (t_anom EO, t_anom IR) from a grid above / below it.
    Feasible: cliff guard ok, OOF objective >= (1 - max_loss) * primary's, and Public/Private stability - the p10 over
    random 50 % image subsets >= (1 - max_loss) * primary's p10 (a higher t_anom can leave a rare cause with a handful
    of matches, which zeroes F1_TEXT on half of the images while the full-OOF objective barely moves).  Candidates
    are checked lazily in preference order; primary's own thresholds are always feasible."""
    p0 = st["primary"]
    s0, res0 = ctx.score(p0, "variants")
    obj0 = s0["objective"]
    p10_0 = ctx.subsets(res0)["p10"]
    step, span = float(ctx.s5["t_anom_step"]), float(ctx.s5["t_anom_span"])
    out = {"base_objective": obj0, "base_subset_p10": p10_0}
    cliff_rescue = ((st.get("rescue") or {}).get("cliff") or {}).get("setting") if ctx.have_v2 else None
    for vname, up, max_loss in (("conservative", True, float(ctx.s5["cons_max_loss"])),
                                ("cliff_safe", False, float(ctx.s5["cliff_max_loss"]))):
        # cliff_safe always runs the v2 rescue (PLAN 策略 5.4); conservative keeps primary's rescue decision
        base = with_rescue(p0, cliff_rescue) if (vname == "cliff_safe" and cliff_rescue) else p0
        grids = {m: _grid(D.resolve_params(base, m)["t_anom"], step, span, up) for m in common.MODS}
        per_mod = {m: {t: ctx.ev.eval_mod(set_mod(base, m, t_anom=t), m) for t in grids[m]} for m in common.MODS}
        table = []
        for te in grids["EO"]:
            for ti in grids["IR"]:
                s = E.summarize({"EO": per_mod["EO"][te], "IR": per_mod["IR"][ti]}, None, ctx.variant, ctx.cids)
                prec = [s["anomaly"][lab]["P_soft"] for lab in fastscore.ANOMALY if s["anomaly"][lab]["n_gt"]]
                table.append({"t_anom_EO": te, "t_anom_IR": ti, "objective": s["objective"], "guard_ok": s["guard_ok"],
                              "anom_precision": float(np.mean(prec)) if prec else 0.0,
                              "anom_precision_count": {lab: s["anomaly"][lab]["P_count"] for lab in fastscore.ANOMALY},
                              "min_cause_recall": s["min_cause_recall"] or 0.0,
                              "mean_cause_recall": (float(np.mean(list(s["cause_recall"].values())))
                                                    if s["cause_recall"] else 0.0),
                              "n_pred_anom": {lab: s["anomaly"][lab]["n_pred"] for lab in fastscore.ANOMALY}})
        feas = [t for t in table if t["guard_ok"] and t["objective"] >= obj0 * (1 - max_loss)]
        if vname == "conservative":
            pref = lambda t: (round(t["anom_precision"], 6), t["objective"])  # noqa: E731
        else:
            pref = lambda t: (round(t["min_cause_recall"], 6), round(t["mean_cause_recall"], 6),  # noqa: E731
                              t["objective"])
        pick, n_checked, rejected = None, 0, []
        for t in sorted(feas, key=pref, reverse=True):
            n_checked += 1
            sub = ctx.subsets({"EO": per_mod["EO"][t["t_anom_EO"]], "IR": per_mod["IR"][t["t_anom_IR"]]})
            t["subset_p10"], t["subset_mean"] = sub["p10"], sub["mean"]
            if sub["p10"] >= p10_0 * (1 - max_loss) - 1e-12:
                pick = t
                break
            rejected.append({"t_anom_EO": t["t_anom_EO"], "t_anom_IR": t["t_anom_IR"],
                             "objective": round(t["objective"], 5), "subset_p10": round(sub["p10"], 5)})
        if pick is None:                                  # nothing stable (primary itself not guarded): keep its t_anom
            t0 = {m: D.resolve_params(base, m)["t_anom"] for m in common.MODS}
            pick = min(table, key=lambda t: abs(t["t_anom_EO"] - t0["EO"]) + abs(t["t_anom_IR"] - t0["IR"]))
        params = set_mod(set_mod(base, "EO", t_anom=pick["t_anom_EO"]), "IR", t_anom=pick["t_anom_IR"])
        rewrite = None
        if vname == "cliff_safe":
            params, rewrite = choose_cliff_rewrite(ctx, params)
        st[vname] = params
        out[vname] = {"max_rel_loss": max_loss, "grid": grids, "pick": pick, "n_feasible_objective": len(feas),
                      "reason_rewrite": rewrite,
                      "v2_rescue": rescue_setting(params),
                      "n_checked_subsets": n_checked, "rejected_unstable": rejected[:20],
                      "table": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in t.items()} for t in table]}
        print(f"  {vname}: t_anom EO {pick['t_anom_EO']} IR {pick['t_anom_IR']} objective {pick['objective']:.5f} "
              f"subset p10 {pick.get('subset_p10', float('nan')):.5f} (primary {p10_0:.5f}) "
              f"precision {pick['anom_precision']:.4f} min-cause-recall {pick['min_cause_recall']:.3f} "
              f"[{len(rejected)} unstable candidates rejected]")
    st["variants"] = out


# ----------------------------------------------------------------------------- step: final
def _copy_res(res: dict) -> dict:
    return {m: r.copy() for m, r in res.items()}


def apply_cliff_rewrite(ctx: Ctx, cliff: dict, res: dict, preds: dict, metas: dict) -> tuple:
    """stage5_decide.enforce_cause_coverage on OOF predictions -> (res copy with the text statistics of the changed
    images recomputed, enforce result)."""
    cause_idx = {c: i for i, c in enumerate(ctx.cids)}
    enf = D.enforce_cause_coverage(preds, metas, int(cliff["min_per_cause"]), float(cliff.get("min_p", 0.0)))
    out = _copy_res(res)
    changed = {c["key"] for c in enf["changes"]}
    for r in out.values():
        for i, k in enumerate(r.keys):
            if k in changed:
                r.tsum[i], r.tcnt[i] = E.image_text_entries(enf["preds"][k], ctx.gt[k], ctx.tabs, cause_idx)
    return out, enf


def choose_cliff_rewrite(ctx: Ctx, params: dict) -> tuple:
    """Keep cliff_safe's reason re-assignment (enforce_cause_coverage, candidates need p(cause) >= cliff_min_p) only if
    it lowers neither the OOF objective nor the Public/Private-like subset p10 and improves at least one of them.  It cannot protect the F1_TEXT cliff
    (that depends on which GT anomalies are matched, not on the sentence), it only moves sentences between causes,
    so it must earn its place on OOF.  -> (params with / without 'cliff', report dict)"""
    cliff = {"min_per_cause": int(ctx.s5["cliff_min_per_cause"]), "min_p": float(ctx.s5.get("cliff_min_p", 0.2))}
    p = copy.deepcopy(params)
    p.pop("cliff", None)
    s0, res0 = ctx.score(p, "cliff_rewrite_off")
    sub0 = ctx.subsets(res0)
    pm = ctx.ev.predict(p)
    preds = {k: pm[k][0] for k in ctx.keys}
    metas = {k: pm[k][1] for k in ctx.keys}
    res1, enf = apply_cliff_rewrite(ctx, cliff, res0, preds, metas)
    s1 = E.summarize(res1, None, ctx.variant, ctx.cids)
    sub1 = ctx.subsets(res1)
    eps = 1e-12
    no_drop = s1["objective"] >= s0["objective"] - eps and sub1["p10"] >= sub0["p10"] - eps
    gain = s1["objective"] > s0["objective"] + eps or sub1["p10"] > sub0["p10"] + eps
    keep = bool(enf["changes"]) and no_drop and gain        # ties: no evidence it helps -> leave the MBR sentences
    rep = {**cliff, "n_changes_oof": len(enf["changes"]), "kept": keep,
           "objective_without": s0["objective"], "objective_with": s1["objective"],
           "subset_p10_without": sub0["p10"], "subset_p10_with": sub1["p10"],
           "counts_before": enf["counts_before"], "counts_after": enf["counts_after"],
           "note": "reason re-assignment only (cannot create matches); kept only if neither OOF objective nor p10 drop "
                   "and at least one improves"}
    if keep:
        p["cliff"] = cliff
    print(f"  cliff_safe reason rewrite: {len(enf['changes'])} OOF changes, objective {s0['objective']:.5f} -> "
          f"{s1['objective']:.5f}, p10 {sub0['p10']:.5f} -> {sub1['p10']:.5f} -> {'kept' if keep else 'dropped'}")
    return p, rep


def image_stats_frame(res: dict, cids: list, variant: str):
    """Per-image sufficient statistics (TIoU sums per class, matched anomaly GT / text sums per cause under
    `variant`, see ModResult.text_sums) -> oof/stage5_image_stats_{name}.parquet (report: worst cases)."""
    import pandas as pd
    fo, grp = common.fold_of(), common.groups()
    rows = []
    for r in res.values():
        T = r.text_sums(variant)
        for i, k in enumerate(r.keys):
            _, mod, stem = common.parse_key(k)
            row = {"key": k, "mod": mod, "stem": stem, "fold": fo.get(stem, -1), "group": grp.get(stem)}
            for ci, c in enumerate(fastscore.CLASSES):
                row.update({f"sr_{c}": r.stats[i, ci, 0], f"ng_{c}": int(r.stats[i, ci, 1]),
                            f"ss_{c}": r.stats[i, ci, 2], f"np_{c}": int(r.stats[i, ci, 3])})
            for ci, c in enumerate(cids):
                if r.gcnt[i, ci] or r.tcnt[i, ci]:
                    row[f"gt_{c}"] = int(r.gcnt[i, ci])
                    row[f"matched_{c}"] = int(r.tcnt[i, ci])
                    row[f"tsum_{c}"] = float(T[i, ci])
            rows.append(row)
    return pd.DataFrame(rows).fillna({c: 0 for c in [f"{p}_{x}" for p in ("gt", "matched", "tsum") for x in cids]})


def meta_frame(preds: dict, metas: dict):
    import pandas as pd
    rows = []
    for k in sorted(preds):
        for j, (o, m) in enumerate(zip(preds[k], metas.get(k, []))):
            rows.append({"key": k, "obj": j, "label": o["label"], "cand_id": m.get("cand_id", -1),
                         "kind": m.get("kind"), "score": m.get("score"), "s_panel": m.get("s_panel"),
                         "s_anom": m.get("s_anom"), "reason_src": m.get("reason_src"), "reason": o.get("reason"),
                         "rescued": bool(m.get("rescued", False)), "v2_r": m.get("v2_r"), "v2_rank": m.get("v2_rank"),
                         "cause_probs": json.dumps(m["cause_probs"]) if m.get("cause_probs") else None,
                         "points": json.dumps(o["points"])})
    return pd.DataFrame(rows)


def verify_with_fastscore(ctx: Ctx, preds: dict, summ: dict) -> dict:
    """Independent re-score of the final predictions: fastscore.f1_tiou + fastscore.f1_text with
    reasonbank.make_sent_score (exact S and robust S_loo; lookup tables for sentences outside the bank, so no live
    BERTScore / GPU) must equal the engine's cached-statistics aggregation."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    bank = rb.load_bank()["cand_index"]
    jobs = [(k, preds.get(k, []), ctx.gt.get(k, [])) for k in ctx.keys]
    n = max(1, min(8, ctx.ev.workers))
    if n > 1 and len(jobs) > 8:                          # == fastscore.all_image_stats, but spawn-safe
        with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as ex:
            stats = dict(ex.map(fastscore._stats_job, jobs, chunksize=max(1, len(jobs) // (n * 4))))
    else:
        stats = dict(fastscore._stats_job(j) for j in jobs)
    loc = fastscore.aggregate(stats)
    out = {"F1_TIoU_fastscore": loc["F1_TIoU"], "F1_TIoU_engine": summ["exact"]["F1_TIoU"]}
    diffs = [abs(loc["F1_TIoU"] - summ["exact"]["F1_TIoU"])]
    for v, robust in (("exact", False), ("robust", True)):
        rs = rb.make_sent_score(robust=robust)
        lookup = E.sent_score_fn(ctx.tabs, ctx.cids, v)
        fn = lambda r, c, rs=rs, lookup=lookup: rs(r, c) if r.strip() in bank else lookup(r, c)  # noqa: E731
        t = fastscore.f1_text(preds, ctx.gt, fn, keys=ctx.keys)
        out[f"F1_TEXT_{v}_fastscore"], out[f"F1_TEXT_{v}_engine"] = t["F1_TEXT"], summ[v]["F1_TEXT"]
        diffs.append(abs(t["F1_TEXT"] - summ[v]["F1_TEXT"]))
    out["max_abs_diff"] = float(max(diffs))
    return out


def step_final(ctx: Ctx, st: dict):
    fo, grp = common.fold_of(), common.groups()
    final = {}
    for name in VARIANT_NAMES:
        p = copy.deepcopy(st[name])
        with common.timed(f"stage5_search/final/{name}"):
            res = _copy_res(ctx.ev.evaluate(p))
            pm = ctx.ev.predict(p)
            preds = {k: pm[k][0] for k in ctx.keys}
            metas = {k: pm[k][1] for k in ctx.keys}
            cliff = None
            if p.get("cliff"):
                res, enf = apply_cliff_rewrite(ctx, p["cliff"], res, preds, metas)
                preds = enf["preds"]
                cliff = {"min_per_cause": p["cliff"]["min_per_cause"], "min_p": p["cliff"].get("min_p", 0.0),
                         "n_changes": len(enf["changes"]),
                         "counts_before": enf["counts_before"], "counts_after": enf["counts_after"]}
            summ = {v: E.summarize(res, None, v, ctx.cids) for v in E.VARIANTS}
            verify = verify_with_fastscore(ctx, preds, summ)
            if verify["max_abs_diff"] > 1e-9:
                raise RuntimeError(f"engine / fastscore mismatch for {name}: {verify}")
            mod_of = lambda k: common.parse_key(k)[1]  # noqa: E731
            final[name] = {
                "summary": {v: {**E.compact(summ[v]), "raw": summ[v]["raw"], "text_why": summ[v]["text_why"],
                                "per_cause": summ[v]["per_cause"], "anomaly": summ[v]["anomaly"],
                                "min_cause_recall": summ[v]["min_cause_recall"],
                                "per_class": summ[v]["per_class"]} for v in E.VARIANTS},
                "by_modality": E.breakdown(res, mod_of, ctx.variant, ctx.cids),
                "by_group": E.breakdown(res, lambda k: grp[E.stem_of(k)], ctx.variant, ctx.cids),
                "by_fold": E.breakdown(res, lambda k: f"fold{fo[E.stem_of(k)]}", ctx.variant, ctx.cids),
                "by_group_modality": E.breakdown(res, lambda k: f"{grp[E.stem_of(k)]}/{mod_of(k)}", ctx.variant,
                                                 ctx.cids),
                "subsets": ctx.subsets(res), "verify": verify, "cliff": cliff,
                "t_anom": {m: D.resolve_params(p, m)["t_anom"] for m in common.MODS},
                "anom_weights": {m: D.anom_weights(D.resolve_params(p, m)) for m in common.MODS},
                "v2_rescue": rescue_setting(p),
                "rescue_effect": rescue_effect(ctx, p) if (ctx.have_v2 and rescue_setting(p)) else None,
            }
            common.save_df(image_stats_frame(res, ctx.cids, ctx.variant), common.OOF / f"stage5_image_stats_{name}.parquet")
            common.save_df(meta_frame(preds, metas), common.OOF / f"stage5_pred_meta_{name}.parquet")
            common.write_json(common.OOF / f"stage5_pred_{name}.json", preds)
            p["_meta"] = {"variant": name, "objective": summ[ctx.variant]["objective"], "text_score": ctx.variant,
                          "F1_TIoU": summ[ctx.variant]["F1_TIoU"], "F1_TEXT": summ[ctx.variant]["F1_TEXT"],
                          "subset_p10": final[name]["subsets"]["p10"], "folds": ctx.folds, "smoke": common.SMOKE,
                          "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            E.write_json_atomic(PARAM_FILES[name], p)
        print(f"  final {name:<13} objective {summ[ctx.variant]['objective']:.5f}  F1_TIoU {summ[ctx.variant]['F1_TIoU']:.4f}"
              f"  F1_TEXT {summ[ctx.variant]['F1_TEXT']:.4f}  (robust text {summ['robust']['F1_TEXT']:.4f})"
              f"  p10 {final[name]['subsets']['p10']:.4f}  verify diff {verify['max_abs_diff']:.1e}")
    st["final"] = final


# ----------------------------------------------------------------------------- main
def write_report_json(ctx: Ctx, st: dict, t_start: float):
    out = {
        "smoke": common.SMOKE, "folds": ctx.folds, "text_score": ctx.variant, "inputs": ctx.info,
        "text_settings": ctx.text_settings,
        "n_keys": len(ctx.keys), "lr_models": ctx.lr_info, "search_space": {m: [s.__dict__ for s in ctx.space[m]]
                                                                              for m in common.MODS},
        "init": st.get("init"), "search": st.get("search_summary"),
        "blocks": {k: {"best_obj": v.get("best_obj")} for k, v in st.get("blocks", {}).items()},
        "refine": st.get("refine"), "select": st.get("select"), "reason": st.get("reason"),
        "rescue": st.get("rescue"),
        "ablation": st.get("ablation"), "variants": st.get("variants"), "final": st.get("final"),
        "params": {n: st.get(n) for n in VARIANT_NAMES},
        "evaluator": {"n_mod_evals": ctx.ev.n_evals, "cache_hits": ctx.ev.n_hits, "workers": ctx.ev.workers},
        "runtime_sec_this_invocation": round(time.time() - t_start, 1),
    }
    common.write_json(SEARCH_JSON, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default=None, help="comma list (default: all 5; smoke: 0,1)")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--force", action="store_true", help="recompute the listed steps (search: restart from scratch)")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--text-score", choices=E.VARIANTS, default=None)
    args = ap.parse_args()
    args.folds = ([int(x) for x in args.folds.split(",") if x.strip()] if args.folds
                  else ([0, 1] if common.SMOKE else list(range(common.N_FOLDS))))
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"unknown steps {bad}; choose from {STEPS}")
    common.seed_everything(int(common.cfg().get("seed", 2026)))
    t_start = time.time()
    ctx = Ctx(args)
    try:
        print(f"[stage5_search] {len(ctx.keys)} OOF images, folds {args.folds}, text score '{ctx.variant}', "
              f"inputs {json.dumps({k: v for k, v in ctx.info.items() if k != 'candidates'})}", flush=True)
        st = load_state(ctx, args.force and "search" in steps)
        if args.force:
            st["steps_done"] = [s for s in st["steps_done"] if s not in steps]
        for step in STEPS:
            if step not in steps:
                continue
            if step in st["steps_done"]:
                print(f"[stage5_search] step {step} done - skip (use --force)")
                continue
            need = {"select": "best", "reason": "primary", "rescue": "primary", "ablate": "primary",
                    "variants": "primary", "final": "cliff_safe"}.get(step)
            if need and need not in st:
                if need == "primary" and "best" in st:
                    st["primary"] = copy.deepcopy(st["best"])
                else:
                    raise SystemExit(f"step {step} needs '{need}' - run the earlier steps first")
            with common.timed(f"stage5_search/{step}"):
                {"search": step_search, "refine": step_refine, "select": step_select, "reason": step_reason,
                 "rescue": step_rescue, "ablate": step_ablate, "variants": step_variants,
                 "final": step_final}[step](ctx, st)
            if step in MUTATING:                          # later steps were computed from the old parameters
                later = STEPS[STEPS.index(step) + 1:]
                stale = [s for s in st["steps_done"] if s in later]
                if stale:
                    print(f"[stage5_search] {step} re-run -> invalidating {stale}")
                st["steps_done"] = [s for s in st["steps_done"] if s not in later]
            st["steps_done"].append(step)
            save_state(st)
            write_report_json(ctx, st, t_start)
        write_report_json(ctx, st, t_start)
        if (not common.SMOKE and set(STEPS) <= set(st["steps_done"])
                and sorted(args.folds) == list(range(common.N_FOLDS))):
            f = st["final"]["primary"]["summary"][ctx.variant]
            common.mark_done("STAGE_5_SEARCH", {"objective": f["objective"], "F1_TIoU": f["F1_TIoU"],
                                                "F1_TEXT": f["F1_TEXT"], "text_score": ctx.variant,
                                                "params": str(PARAM_FILES["primary"])})
    finally:
        ctx.close()
    print(f"[stage5_search] done in {time.time() - t_start:.0f}s -> {SEARCH_JSON}")


if __name__ == "__main__":
    main()
