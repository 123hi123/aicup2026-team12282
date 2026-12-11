# -*- coding: utf-8 -*-
"""s07b: how much does an UNKNOWN public image list change the decode?

The crack column proves the public list is a strict subset of the 696 pairs (see REPORT).  All upload equations
are homogeneous in (N, H, T), so only the box counts per atom inside the public list matter.  Monte-Carlo: draw a
public list (fraction f of the images, sampled per image or per burst segment), recount every atom inside it and
re-solve the tier-2 LP (ref + v1 families) with those counts.  A draw whose LP is infeasible is impossible given
the recorded scores and is rejected (approximate Bayesian computation with a uniform prior on lists).

Reported per accepted draw: H' / f_images (full-set equivalent), hit-rate bounds (mass / public boxes) of key sets.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import dlib as D
import s05_lp as L
import s06_bounds as B

rng = np.random.default_rng(20261130)
MA = pd.read_parquet(f"{D.WS}/module_atoms.parquet")
seg = json.load(open(f"{D.WS}/segments.json"))
keys = sorted(MA.key.unique())
kidx = {k: i for i, k in enumerate(keys)}
nK, nA = len(keys), L.nA
M = np.zeros((nK, nA))
np.add.at(M, (MA.key.map(kidx).to_numpy(), MA.aid.to_numpy()), 1.0)
segid = np.array([seg[k] for k in keys])
segs = np.unique(segid)

SETS = {
    "V992": B.V, "G246": B.G, "Gm87": B.Gm, "Gr159": B.Gr, "TM121": B.TM, "D120": B.Dm, "X187": B.Xx, "C337": B.C,
    "C&V": B.C & B.V, "C-V notFINAL": B.C & ~B.V & ~B.FIN, "V-H2": B.V & ~B.H2, "H2-FINAL": B.H2 & ~B.FIN,
    "outFINAL support2": ~B.FIN & B.col & (B.support == 2), "D2-PB-FINAL": B.D2 & ~B.PB & ~B.FIN,
    "gray88 rule atom": (~B.col) & B.G & ~B.Gm & B.f("in_v2p") & B.f("in_pc") & ~B.TMA & ~B.f("in_off"),
    "ALL colour": B.col, "ALL gray": ~B.col, "FINAL": B.FIN,
}


def run(f, mode, n_draw, tier=2):
    out = []
    acc = 0
    for d in range(n_draw):
        if mode == "image":
            pub = rng.random(nK) < f
        else:
            pick = rng.random(len(segs)) < f
            pub = np.isin(segid, segs[pick])
        fa = pub.mean()
        nn = M[pub].sum(0)
        m = L.Model(tier=tier, n_override=nn, f_extra=fa)
        if not m.feasible():
            out.append(dict(ok=False, f_img=fa))
            continue
        acc += 1
        row = dict(ok=True, f_img=fa)
        lo, hi = m.minmax(var=m.iH)
        row["H_full_lo"], row["H_full_hi"] = lo / fa, hi / fa
        for name, mask in SETS.items():
            tot = nn[mask].sum()
            if tot <= 0:
                continue
            lo, hi = m.minmax(mask=mask)
            row[name + "|lo"], row[name + "|hi"] = lo / tot, hi / tot
            row[name + "|n"] = tot
        out.append(row)
    return pd.DataFrame(out), acc


if __name__ == "__main__":
    nd = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    res = {}
    for f, mode in ((0.85, "image"), (0.7, "image"), (0.7, "segment"), (0.5, "image"), (0.5, "segment")):
        t0 = time.time()
        df, acc = run(f, mode, nd)
        tag = f"f={f} by {mode}"
        print(f"\n== {tag}: accepted {acc}/{nd} draws ({time.time() - t0:.0f}s)")
        ok = df[df.ok]
        if not len(ok):
            continue
        q = lambda s: np.percentile(s.dropna(), [5, 50, 95])
        print("   H' full-set equivalent (mid of LP range): p5/p50/p95 = %.0f / %.0f / %.0f" % tuple(q((ok.H_full_lo + ok.H_full_hi) / 2)))
        rows = []
        for name in SETS:
            if name + "|lo" not in ok:
                continue
            lo5, lo50, lo95 = q(ok[name + "|lo"]); hi5, hi50, hi95 = q(ok[name + "|hi"])
            rows.append(dict(set=name, lo_p5=lo5, lo_p50=lo50, lo_p95=lo95, hi_p5=hi5, hi_p50=hi50, hi_p95=hi95,
                             frac_lo_gt_BE=float((ok[name + "|lo"] > L.BE).mean()), frac_hi_lt_BE=float((ok[name + "|hi"] < L.BE).mean())))
        R = pd.DataFrame(rows)
        pd.set_option("display.width", 250)
        print((R.set_index("set") * 100).round(1).to_string())
        res[tag] = dict(accepted=acc, n=nd, table=R.to_dict(orient="records"),
                        H_full=[float(x) for x in q((ok.H_full_lo + ok.H_full_hi) / 2)])
        df.to_parquet(f"{D.WS}/s07b_draws_{f}_{mode}.parquet", index=False)
    json.dump(res, open(f"{D.WS}/s07b_public_list_mc.json", "w"), indent=1)
