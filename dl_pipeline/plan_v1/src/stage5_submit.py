# -*- coding: utf-8 -*-
"""Stage 5b (PLAN.md 四 Stage 5.2): apply the three calibrated parameter sets to the test tables.

    python src/stage5_submit.py                                # primary, conservative, cliff_safe
    python src/stage5_submit.py --variants primary --workers 12
    AICUP_SMOKE=1 AICUP_PLAN=$HOME/aicup/plan_v1_smoke_s5 python src/stage5_submit.py

Inputs : configs/stage5_{best,conservative,cliff_safe}_params.json (stage5_search.py), test_preds/candidates.parquet
         (+ crop_cls_probs.parquet, reason_mbr.parquet when present), cache/masks/test.
Outputs: submissions/sub_v1_{primary,conservative,cliff_safe}.json  - keys exactly common.test_keys() (empty list when
         nothing is predicted), json.dumps(ensure_ascii=False, allow_nan=False), UTF-8 without BOM; each one must
         pass `python shared_data/eval_kit/make_submission.py --check` (the script aborts otherwise);
         submissions/SHA256SUMS.txt (all sub_*.json); test_preds/stage5_pred_meta_{variant}.parquet (provenance:
         cand_id, kind, scores, cause probs - used by the report's pseudo-label readiness section);
         diagnostics/stage5_submit_stats.json (objects per class / modality, reason-cluster histograms,
         comparison with the official baseline submission sub_v0_official_baseline.json).
cliff_safe: lower t_anom + v2 rescue (more matches for rare causes); IF stage5_search kept it (params.cliff present:
the re-assignment lowered neither the OOF objective nor the subset p10) the reasons are re-assigned so that every cause
cluster is named on >= params.cliff.min_per_cause emitted anomalies with p(cause) >= params.cliff.min_p
(stage5_decide.enforce_cause_coverage; this moves sentences, it cannot create matches, so it is no cliff guarantee).
末端亮點 v2 rescue (params IR.v2_rescue; always on in cliff_safe): thresholds are ECDF levels evaluated per IR domain
(gray test IR vs the 200 pseudo-colour test IR, stage5_engine.add_v2_levels); stage5_submit_stats.json reports the
rescued hotspots per domain (a pseudo-colour rate far above the gray rate would flag a domain-transfer problem).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage5_decide as D  # noqa: E402
import stage5_engine as E  # noqa: E402
from stage5_search import PARAM_FILES, meta_frame  # noqa: E402

SUB_NAMES = {"primary": "sub_v1_primary.json", "conservative": "sub_v1_conservative.json",
             "cliff_safe": "sub_v1_cliff_safe.json"}
BASELINE_NAME = "sub_v0_official_baseline.json"
STATS_JSON = common.DIAG / "stage5_submit_stats.json"
ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}


def validate(sub: dict, keys: list):
    """Our own stricter-than-official checks (modality labels, 4-point valid quads, non-empty anomaly reasons)."""
    import shapely
    if list(sub) != keys:
        raise ValueError("submission keys differ from test_images.csv")
    n_tot = 0
    for k, objs in sub.items():
        mod = common.parse_key(k)[1]
        if len(objs) > 500:
            raise ValueError(f"{k}: {len(objs)} objects > 500")
        n_tot += len(objs)
        for o in objs:
            if o["label"] not in ALLOWED[mod]:
                raise ValueError(f"{k}: label {o['label']} not allowed on {mod}")
            pts = o["points"]
            if len(pts) != 4 or not all(isinstance(v, float) and np.isfinite(v) for p in pts for v in p):
                raise ValueError(f"{k}: bad points {pts}")
            g = shapely.Polygon(pts)
            if not g.is_valid or g.area < 1.0:
                raise ValueError(f"{k}: invalid polygon {pts}")
            if o["label"] != "solar_panel":
                r = o.get("reason")
                if not isinstance(r, str) or not r.strip() or len(r) > 500:
                    raise ValueError(f"{k}: bad reason {r!r}")
    if n_tot > 400000:
        raise ValueError(f"{n_tot} objects > 400000")


def write_submission(path: Path, sub: dict):
    text = json.dumps(sub, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))            # UTF-8, no BOM
    tmp.replace(path)


def official_check(path: Path) -> dict:
    cmd = [sys.executable, str(common.EVAL_KIT / "make_submission.py"), "--check", str(path),
           "--test-images", str(common.EVAL_KIT / "test_images.csv")]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout + r.stderr).strip().splitlines()
    return {"returncode": r.returncode, "passed": r.returncode == 0, "tail": out[-12:]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bank_cluster(reason: str, label: str) -> str:
    """Cluster of an emitted sentence without live BERTScore ('non_bank' for free text such as the baseline's)."""
    if (reason or "").strip() not in rb.load_bank()["cand_index"]:
        return "non_bank"
    return D.cluster_of_sentence(reason, label) or "non_bank"


def sub_stats(sub: dict) -> dict:
    per_cls = collections.Counter()
    per_mod = collections.Counter()
    per_img = []
    clusters = {lab: collections.Counter() for lab in rb.ANOMALY_LABELS}
    distinct = {lab: set() for lab in rb.ANOMALY_LABELS}
    for k, objs in sub.items():
        mod = common.parse_key(k)[1]
        per_img.append(len(objs))
        for o in objs:
            per_cls[o["label"]] += 1
            per_mod[f"{mod}:{o['label']}"] += 1
            if o["label"] in clusters:
                r = o.get("reason") or ""
                clusters[o["label"]][bank_cluster(r, o["label"])] += 1
                distinct[o["label"]].add(r.strip())
    a = np.array(per_img) if per_img else np.zeros(1)
    return {"n_images": len(sub), "n_images_nonempty": int((a > 0).sum()), "n_objects": int(a.sum()),
            "objects_per_class": dict(per_cls), "objects_per_modality_class": dict(sorted(per_mod.items())),
            "objects_per_image": {"p50": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": int(a.max())},
            "reason_cluster_hist": {lab: dict(sorted(c.items())) for lab, c in clusters.items()},
            "n_distinct_reasons": {lab: len(s) for lab, s in distinct.items()}}


def rescue_stats(params: dict, metas: dict, preds: dict, pseudo: frozenset) -> dict:
    """Rescued hotspots per IR domain (gray / pseudo-colour) vs all emitted hotspots and images of that domain."""
    r = D.resolve_params(params, "IR")
    out = {"enabled": bool(r["v2_rescue"]),
           "setting": {k: r[k] for k in ("v2_u_zknn_min", "v2_u_dself_min", "v2_rank_max", "v2_min_anom")}
           if r["v2_rescue"] else None, "by_domain": {}}
    for dom in ("gray", "pseudo"):
        ks = [k for k in metas if common.parse_key(k)[1] == "IR" and ((k in pseudo) == (dom == "pseudo"))]
        n_res = sum(bool(m.get("rescued")) for k in ks for m in metas[k])
        n_hot = sum(o["label"] == "hotspot" for k in ks for o in preds[k])
        out["by_domain"][dom] = {"n_images": len(ks), "n_hotspot": n_hot, "n_rescued": n_res,
                                 "rescued_per_100_images": round(100.0 * n_res / len(ks), 2) if ks else None,
                                 "n_images_with_rescue": sum(any(m.get("rescued") for m in metas[k]) for k in ks)}
    return out


def v2_domain_calibration(df) -> dict:
    """Label-free check of the per-domain ECDF levels on the test IR candidates (mask_frac >= 0.5): the share of
    candidates above high levels should be of the same order in gray and pseudo-colour images; 'pseudo_gray_ref'
    = the pseudo-colour candidates scored with the GRAY reference (what transferring gray thresholds would do)."""
    if "v2_u_dself" not in df.columns:
        return {}
    d = df[(df["mod"] == "IR") & (df.get("mask_frac", 1.0) >= 0.5) & df["v2_u_dself"].notna()]
    out = {}
    for dom, g in d.groupby("v2_domain"):
        out[dom] = {"n_cand": int(len(g)), "n_images": int(g["key"].nunique()),
                    "v2_dself_p50": float(g["v2_dself"].median()),
                    **{f"frac_{c}_ge_{t}": float((g[f"v2_u_{c}"] >= t).mean()) for c in ("dself", "zknn")
                       for t in (0.98, 0.995)}}
    p = d[d["v2_domain"] == "pseudo"]
    refs = E.v2_references(str(E.s5().get("v2_ref_pseudo") or "rt"))
    if len(p) and refs is not None:
        ud, uz = E.v2_levels(p["v2_dself"], p["v2_zknn"], np.zeros(len(p), dtype=bool), refs)
        out["pseudo_gray_ref"] = {"n_cand": int(len(p)), **{f"frac_{c}_ge_{t}": float((u >= t).mean())
                                                            for c, u in (("dself", ud), ("zknn", uz))
                                                            for t in (0.98, 0.995)}}
    return out


def baseline_path() -> Path | None:
    for d in (common.SUBS, common.PLAN_MAIN / "submissions"):
        if (d / BASELINE_NAME).exists():
            return d / BASELINE_NAME
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default=",".join(SUB_NAMES))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in SUB_NAMES]
    if bad:
        raise SystemExit(f"unknown variants {bad}")
    missing = [str(PARAM_FILES[v]) for v in variants if not PARAM_FILES[v].exists()]
    if missing:
        raise SystemExit(f"parameter files missing (run stage5_search.py first): {missing}")
    t0 = time.time()
    keys_all = common.test_keys()
    use = set(E.test_stems())
    keys = [k for k in keys_all if E.stem_of(k) in use]
    workers = args.workers or int(E.s5()["workers"])
    with common.timed("stage5_submit/load"):
        df, info = E.load_split("test", keys, workers=workers)
        cands = E.cands_by_key(df)
    pseudo = E.ir_pseudo_keys()
    info["n_keys_used"] = len(keys)
    info["n_keys_without_cand"] = sum(k not in cands for k in keys)
    print(f"[stage5_submit] {len(keys)}/{len(keys_all)} test images, inputs "
          f"{json.dumps({k: v for k, v in info.items() if k != 'candidates'})}", flush=True)
    report = {"smoke": common.SMOKE, "inputs": info, "submissions": {},
              "v2_domain_calibration": v2_domain_calibration(df)}
    with E.Evaluator(keys, cands, None, None, None, workers=workers) as ev:
        for name in variants:
            params = common.read_json(PARAM_FILES[name])
            with common.timed(f"stage5_submit/{name}"):
                pm = ev.predict(params)
                preds = {k: pm[k][0] for k in keys}
                metas = {k: pm[k][1] for k in keys}
                cliff = None
                if params.get("cliff"):
                    enf = D.enforce_cause_coverage(preds, metas, int(params["cliff"]["min_per_cause"]),
                                                   float(params["cliff"].get("min_p", 0.0)))
                    preds = enf["preds"]
                    cliff = {"min_per_cause": params["cliff"]["min_per_cause"],
                             "min_p": params["cliff"].get("min_p", 0.0), "n_changes": len(enf["changes"]),
                             "counts_before": enf["counts_before"], "counts_after": enf["counts_after"],
                             "changes": enf["changes"][:50]}
                sub = {k: preds.get(k, []) for k in keys_all}
                validate(sub, keys_all)
                path = common.SUBS / SUB_NAMES[name]
                write_submission(path, sub)
                chk = official_check(path)
                if not chk["passed"]:
                    raise SystemExit(f"make_submission.py --check FAILED for {path}:\n" + "\n".join(chk["tail"]))
                common.save_df(meta_frame(preds, metas), common.TEST_PREDS / f"stage5_pred_meta_{name}.parquet")
            st = sub_stats(sub)
            report["submissions"][name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path),
                                           "check": chk, "stats": st, "cliff": cliff,
                                           "params_meta": params.get("_meta"),
                                           "t_anom": {m: D.resolve_params(params, m)["t_anom"] for m in common.MODS},
                                           "anom_weights": {m: D.anom_weights(D.resolve_params(params, m))
                                                            for m in common.MODS},
                                           "v2_rescue": rescue_stats(params, metas, preds, pseudo)}
            rd = report["submissions"][name]["v2_rescue"]["by_domain"]
            print(f"  {name:<13} check PASSED  objects {st['n_objects']}  per class {st['objects_per_class']}"
                  f"  reasons {st['reason_cluster_hist']}  v2-rescued gray/pseudo "
                  f"{rd['gray']['n_rescued']}/{rd['pseudo']['n_rescued']}", flush=True)
    sums = []
    for p in sorted(common.SUBS.glob("sub_*.json")):
        sums.append(f"{sha256(p)}  {p.name}")
    (common.SUBS / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    bp = baseline_path()
    if bp is not None:
        report["baseline"] = {"path": str(bp), "stats": sub_stats(common.read_json(bp))}
        b = report["baseline"]["stats"]["objects_per_class"]
        print(f"  {'baseline':<13} objects {report['baseline']['stats']['n_objects']}  per class {b}")
    report["sha256sums"] = sums
    report["runtime_sec"] = round(time.time() - t0, 1)
    common.write_json(STATS_JSON, report)
    if not common.SMOKE and set(variants) == set(SUB_NAMES):
        common.mark_done("STAGE_5_SUBMIT", {n: {"sha256": v["sha256"], "n_objects": v["stats"]["n_objects"]}
                                            for n, v in report["submissions"].items()})
    print(f"[stage5_submit] done in {report['runtime_sec']}s -> {common.SUBS}")


if __name__ == "__main__":
    main()
