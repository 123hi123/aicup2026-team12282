# -*- coding: utf-8 -*-
"""Smoke test of the reasonbank API contract (run on biglaptop after stage0_bertbank):

    CUDA_VISIBLE_DEVICES= python tests/test_reasonbank.py      # CPU is enough (one live BERTScore call)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

import common  # noqa: E402
import fastscore  # noqa: E402
import reasonbank as rb  # noqa: E402


def main():
    b = rb.load_bank()
    assert len(b["sentences"]) == 129, len(b["sentences"])
    assert b["S"].shape == (len(b["candidates"]), len(b["cluster_ids"]))
    assert b["BS"].shape == (len(b["candidates"]), 129)
    for lab in rb.ANOMALY_LABELS:
        cids = rb.clusters_for(lab)
        assert cids and all(c.startswith(lab + "_") for c in cids)
        assert abs(sum(rb.prior(lab).values()) - 1) < 1e-6
        for c in cids:
            refs = rb.refs_of(c)
            assert rb.medoid(c) in refs
            # every member is its own reference -> s == 1
            assert all(abs(rb.make_sent_score()(r, c) - 1.0) < 1e-4 for r in refs)
        s, e = rb.mbr_select(rb.prior(lab), lab)
        assert b["cand_label"][b["cand_index"][s]] == lab and -1.5 < e <= 1.0 + 1e-6
        sents, exp = rb.mbr_select_batch(np.eye(len(cids)), lab)
        assert all(rb.cause_of_reason(x, lab) == c for x, c in zip(sents, cids) if x in b["sent_index"]), sents
    # every GT reason maps exactly; GT used as prediction gives F1_TEXT == 1
    gt = rb.gt_with_causes(common.load_gt())
    n = sum(1 for objs in gt.values() for o in objs if o["label"] in rb.ANOMALY_LABELS)
    assert all(o.get("cause") for objs in gt.values() for o in objs if o["label"] in rb.ANOMALY_LABELS)
    pred = {k: [dict(o) for o in v if o["label"] in rb.ANOMALY_LABELS] for k, v in gt.items()}
    t = fastscore.f1_text(pred, gt, rb.make_sent_score())
    assert abs(t["F1_TEXT"] - 1.0) < 1e-6, t
    # blank reason -> 0 ; unseen sentence -> live BERTScore, nearest-cluster assignment within the label
    ss = rb.make_sent_score()
    assert ss("   ", rb.clusters_for("crack")[0]) == 0.0
    unseen = "模組板明顯破裂，導電路徑受到損傷。"
    c = rb.cause_of_reason(unseen, "crack")
    v = ss(unseen, c)
    assert c in rb.clusters_for("crack") and 0.3 < v < 1.0, (c, v)
    # LOO rule: S_loo <= S everywhere; hedges lose their nearest member in every cluster (no S_loo == S inflation)
    S, L = b["S"], b["S_loo"]
    assert (L <= S + 1e-6).all()
    hed = np.array([k == "hedge" for k in b["cand_kind"]])
    if hed.any():
        frac_eq = float((np.abs(L[hed] - S[hed]) < 1e-6).mean())
        assert frac_eq < 0.05, f"hedge S_loo still equals S on {frac_eq:.1%} of entries"
    # blend endpoints == S / S_loo; blend in the middle is the convex mix
    assert np.allclose(rb.score_matrix(blend=1.0), S) and np.allclose(rb.score_matrix(blend=0.0), L)
    assert np.allclose(rb.score_matrix(blend=0.3), 0.3 * S + 0.7 * L)
    lab = "hotspot"
    pr = rb.prior(lab)
    assert rb.mbr_select(pr, lab, blend=1.0) == rb.mbr_select(pr, lab)
    assert rb.mbr_select(pr, lab, blend=0.0) == rb.mbr_select(pr, lab, robust=True)
    P = np.tile(np.array([pr[c] for c in rb.clusters_for(lab)]), (3, 1))
    s_b, e_b = rb.mbr_select_batch(P, lab, blend=0.5)
    assert s_b[0] == rb.mbr_select(pr, lab, blend=0.5)[0] and abs(e_b[0] - rb.mbr_select(pr, lab, blend=0.5)[1]) < 1e-9
    w = {c: (5.0 if i == len(pr) - 1 else 1.0) for i, c in enumerate(rb.clusters_for(lab))}
    assert rb.mbr_select_batch(P, lab, cause_weights=w)[0][0] == rb.mbr_select(pr, lab, cause_weights=w)[0]
    ssb = rb.make_sent_score(blend=0.5)
    m0 = rb.medoid(rb.clusters_for(lab)[0])
    assert abs(ssb(m0, rb.clusters_for(lab)[0]) - 0.5 * (1.0 + rb.make_sent_score(robust=True)(m0, rb.clusters_for(lab)[0]))) < 1e-6
    print(f"reasonbank OK: {n} GT anomalies, {len(b['candidates'])} candidates, unseen -> {c} s={v:.3f}")


if __name__ == "__main__":
    main()
