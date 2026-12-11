# -*- coding: utf-8 -*-
"""SMOKE-ONLY helper: synthesise stage-2/3 outputs so stage 4 can be smoke-tested before stages 2/3 exist.

    AICUP_SMOKE=1 AICUP_PLAN=$HOME/aicup/plan_v1_smoke_s4 python src/stage4_smoke_fake.py [--folds 0,1]

Writes (in the smoke PLAN tree only; refuses to run otherwise), with exactly the SCHEMAS.md columns:
    oof/candidates.parquet, oof/crop_cls_probs.parquet          (train stems of the smoke subsets of --folds)
    test_preds/candidates.parquet, test_preds/crop_cls_probs.parquet   (smoke test stems)
OOF candidates = GT quads with corner jitter (+ random misses and shifted false positives) so gt_idx / gt_iou /
gt_cause are realistic; test candidates = connected components of the stage-1 foreground mask (quad_from_mask).
Probabilities are random but plausible (anomaly GTs get high p_anom; cause_probs peak on the true cause ~75 %).
crop_cls_probs also carries the SCHEMAS.md contract extension: thermal_v2.FEATURE_COLS_IR + FEATURE_COLS_EO (0.0 for
the other modality) + v2_score + tv_mode - REAL features computed with stage 3's module-set rule (stage3_v2 via
stage4_features.compute_v2) for every candidate and GT row, exactly what stage 3 delivers.
NOTHING here is a model - never use these files outside smoke tests.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import reasonbank as rb  # noqa: E402
import stage4_common as S  # noqa: E402
import stage4_features as SF  # noqa: E402

N_EMB = 32


def _guard():
    if not C.SMOKE or C.PLAN.resolve() == C.PLAN_MAIN.resolve():
        raise SystemExit("stage4_smoke_fake.py only runs with AICUP_SMOKE=1 and AICUP_PLAN pointing to a smoke tree")


def _jitter(q, rng, sigma):
    q = np.asarray(q, dtype=np.float64)
    e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    short = max(2.0, float(min((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)))
    return C.order_quad(q + rng.normal(0, sigma * short, q.shape))


def _quad_feats(q, panel_med):
    e = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1)
    a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
    area = C.poly_area(q)
    return area, max(a, b) / max(1e-6, min(a, b)), area / panel_med if panel_med > 0 else 1.0


class Gen:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.cids = {lab: rb.clusters_for(lab) for lab in rb.ANOMALY_LABELS}
        self.prior = {lab: np.array([rb.prior(lab)[c] for c in self.cids[lab]]) for lab in rb.ANOMALY_LABELS}
        r = np.random.default_rng(seed + 1)
        self.emb_mu = {c: r.normal(0, 0.8, N_EMB) for lab in self.cids for c in self.cids[lab]}

    def cause_probs(self, lab, cause):
        K = len(self.cids[lab])
        if cause in self.cids[lab]:
            t = self.cids[lab].index(cause)
            peak = t if self.rng.random() < 0.75 else int(self.rng.integers(K))
            a = np.full(K, 0.6)
            a[peak] += 3.0
        else:
            a = 0.5 + 3.0 * self.prior[lab]
        return S.pjson(S.vdict(self.rng.dirichlet(a), self.cids[lab]))

    def crop_row(self, ids, lab, is_anom, cause, hard=False):
        rng = self.rng
        p = rng.beta(8, 2) if is_anom else (rng.beta(2, 3) if hard else rng.beta(1, 20))
        pc = float(np.clip(p + rng.normal(0, 0.05), 0, 1))
        ps = float(np.clip(p + rng.normal(0, 0.05), 0, 1))
        emb = rng.normal(0, 1, N_EMB) + (self.emb_mu[cause] if cause in self.emb_mu else 0.0)
        row = dict(ids, p_anom_convnext=pc, p_anom_swin=ps, p_anom=(pc + ps) / 2,
                   cause_probs=self.cause_probs(lab, cause))
        row.update({f"emb_{i}": float(v) for i, v in enumerate(emb)})
        row.update(ctx_rel_mean=float(rng.normal(0.8 if is_anom else 0.0, 1)),
                   ctx_rel_std=float(abs(rng.normal(1.2 if is_anom else 1.0, 0.3))),
                   ctx_rank=float(rng.random()))
        return row

    def cand_feats(self, q, panel_med, n_total, is_anom, is_fp):
        rng = self.rng
        area, aspect, rel = _quad_feats(q, panel_med)
        n_src = int(rng.integers(1, max(2, n_total // 2) + 1)) if is_fp else int(rng.integers(max(1, n_total - 1), n_total + 1))
        hi, lo = rng.uniform(0.55, 0.95), rng.uniform(0.0, 0.3)
        fp_, fa = (lo, hi) if is_anom else (hi, lo)
        if is_fp:
            fp_, fa = fp_ * 0.4, fa * 0.4
        return dict(n_src=n_src, n_src_total=n_total, f_vote=n_src / n_total,
                    f_panel_seg=fp_ * rng.uniform(0.85, 1), f_panel_obb=fp_ * rng.uniform(0.85, 1),
                    f_anom_seg=fa * rng.uniform(0.85, 1), f_anom_obb=fa * rng.uniform(0.85, 1),
                    f_max_panel=min(1.0, fp_ * 1.05), f_max_anom=min(1.0, fa * 1.05),
                    area=area, aspect=aspect, rel_area=rel, mask_frac=float(rng.uniform(0.9, 1.0)),
                    corner_std=float(rng.uniform(0, 0.05)))


def fake_oof(gen: Gen, stems: list):
    gt = rb.gt_with_causes(C.load_gt())
    cands, crops = [], []
    rng = gen.rng
    for stem in stems:
        for mod in C.MODS:
            key = C.key_of("train", mod, stem)
            objs = gt.get(key, [])
            anom = C.ANOM[mod]
            quads = [C.quad_from_points(o["points"]) for o in objs]
            pan = [C.poly_area(q) for q, o in zip(quads, objs) if o["label"] == "solar_panel"]
            med = float(np.median(pan)) if pan else float(np.median([C.poly_area(q) for q in quads] or [1.0]))
            ids = dict(key=key, split="train", mod=mod, stem=stem)
            for gi, (o, q) in enumerate(zip(objs, quads)):           # GT rows of crop_cls_probs
                crops.append(gen.crop_row(dict(ids, source="gt", cand_id=-1, gt_idx=gi), anom,
                                          o["label"] == anom, o.get("cause")))
            cid = 0
            for gi, (o, q) in enumerate(zip(objs, quads)):
                is_anom = o["label"] == anom
                if rng.random() < (0.05 if is_anom else 0.03):       # detector miss
                    continue
                cq = _jitter(q, rng, 0.03)
                iou = C.poly_iou(cq, q)
                row = dict(ids, cand_id=cid, poly=C.poly_to_json(cq),
                           **gen.cand_feats(cq, med, 4, is_anom, False),
                           gt_idx=gi if iou >= 0.1 else -1, gt_iou=float(iou),
                           gt_label=o["label"] if iou >= 0.1 else None,
                           gt_cause=o.get("cause") if (iou >= 0.1 and is_anom) else None)
                cands.append(row)
                crops.append(gen.crop_row(dict(ids, source="cand", cand_id=cid, gt_idx=-1), anom,
                                          is_anom and iou >= 0.5, o.get("cause") if is_anom else None))
                cid += 1
            n_fp = int(rng.random() < 0.3) + int(rng.random() < 0.1)
            for _ in range(n_fp if quads else 0):                     # shifted false positives
                q = quads[int(rng.integers(len(quads)))]
                e = np.linalg.norm(q[1] - q[0])
                cq = C.order_quad(q + rng.normal(0, 0.4 * e, 2))
                ious = [C.poly_iou(cq, g) for g in quads]
                bi = int(np.argmax(ious))
                bv = float(ious[bi])
                cands.append(dict(ids, cand_id=cid, poly=C.poly_to_json(cq), **gen.cand_feats(cq, med, 4, False, True),
                                  gt_idx=bi if bv >= 0.1 else -1, gt_iou=bv,
                                  gt_label=objs[bi]["label"] if bv >= 0.1 else None,
                                  gt_cause=objs[bi].get("cause") if (bv >= 0.1 and objs[bi]["label"] == anom) else None))
                crops.append(gen.crop_row(dict(ids, source="cand", cand_id=cid, gt_idx=-1), anom, False, None,
                                          hard=rng.random() < 0.3))
                cid += 1
    return pd.DataFrame(cands), pd.DataFrame(crops)


def fake_test(gen: Gen, stems: list):
    cands, crops = [], []
    rng = gen.rng
    for stem in stems:
        for mod in C.MODS:
            key = C.key_of("test", mod, stem)
            m = C.load_mask("test", mod, stem).astype(np.uint8)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            quads = []
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < 50:
                    continue
                q = C.quad_from_mask(lab == i)
                if q is not None:
                    quads.append(q)
            med = float(np.median([C.poly_area(q) for q in quads])) if quads else 1.0
            ids = dict(key=key, split="test", mod=mod, stem=stem)
            for cid, q in enumerate(quads):
                is_anom = rng.random() < 0.06
                cands.append(dict(ids, cand_id=cid, poly=C.poly_to_json(q), **gen.cand_feats(q, med, 20, is_anom, False)))
                r = gen.crop_row(dict(ids, source="cand", cand_id=cid, gt_idx=-1), C.ANOM[mod], is_anom, None)
                crops.append(r)
    return pd.DataFrame(cands), pd.DataFrame(crops)


def add_v2(cand: pd.DataFrame, crop: pd.DataFrame) -> pd.DataFrame:
    """crop_cls_probs + thermal_v2 FEATURE_COLS (contract extension; other modality 0.0) for every row."""
    ctx = SF.ImageContext(cand, crop)
    gt = C.load_gt()
    g = crop[crop["source"] == "gt"]
    tg: dict = {}
    for key, gi in zip(g["key"], g["gt_idx"]):
        tg.setdefault(key, []).append((int(gi), C.quad_from_points(gt[key][int(gi)]["points"])))
    with SF._executor(int(S.s4()["features"]["workers"])) as ex:
        v2c, v2g = SF.compute_v2(ctx, set(ctx.by_key), {}, tg, ex, all_cands=True)
    a = crop[crop["source"] == "cand"].merge(v2c, on=["key", "cand_id"], how="left")
    b = crop[crop["source"] == "gt"].merge(v2g, on=["key", "gt_idx"], how="left")
    out = SF.add_v2_score(pd.concat([b, a], ignore_index=True))
    cols = SF.V2_ALL + ["v2_score"]
    out[cols] = out[cols].fillna(0.0)                    # contract: 0.0 for the other modality
    return out


def main():
    _guard()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1")
    args = ap.parse_args()
    folds = S.parse_folds(args.folds)
    gen = Gen(S.seed() + 404)
    tr = sorted(S.stems_in_scope("oof", folds))
    te = S.test_stems()
    with C.timed("stage4_smoke_fake"):
        oc, op = fake_oof(gen, tr)
        tc, tp = fake_test(gen, te)
        op, tp = add_v2(oc, op), add_v2(tc, tp)
        C.save_df(oc, S.UP[("oof", "cand")])
        C.save_df(op, S.UP[("oof", "crop")])
        C.save_df(tc, S.UP[("test", "cand")])
        C.save_df(tp, S.UP[("test", "crop")])
    print(f"fake OOF: {len(tr)} stems, {len(oc)} candidates, {len(op)} crop rows "
          f"({int((op.source == 'gt').sum())} gt); test: {len(te)} stems, {len(tc)} candidates")


if __name__ == "__main__":
    main()
