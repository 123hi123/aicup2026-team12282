# -*- coding: utf-8 -*-
"""s06: bounds table for atoms / named unions under several LP settings (+ max-entropy central estimate).

Settings
  N1  ref-family uploads only (10 files, identical boxes), nominal model (rounding intervals only, s<=1)
  N2  + v1-family uploads (5 files, kappa in [0.985, 1.015])
  N3  + official-box uploads of the teammate (v0, colour-only probe, v20->v47 differential; kappa in [0.90, 1.00])
  R3  N3 + per-atom rho deviation eps = 1 %
  C3  R3 + calibrated cap: mean s of the true hotspots of any atom <= 0.975
  D3  R3 + public-subset sampling slack (public fraction f = 0.7, design effect 2, z = 1.64)
Outputs: bounds.csv, bounds.json (per set: n, n_in_final, lo/hi mass per setting, maxent estimate).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import dlib as D
import s05_lp as L

atoms = L.atoms
n = L.n
col = atoms.col.to_numpy(bool)
f = lambda c: atoms[c].to_numpy(bool)
V = f("in_v20a") & col
G = f("in_v20a") & ~col
Gm = f("in_grayn") & ~col
Gr = G & ~Gm
C = f("in_cs") & col
H2 = f("in_h2") & col
FIN = f("in_final")
TM = FIN & ~f("in_v20a")
TMc, TMg = TM & col, TM & ~col
Xx = f("in_n1100") & ~FIN
Dm = V & ~f("in_tdem")
P = f("in_v2p") & col
Pg = f("in_v2p") & ~col
PB = f("in_pb") & col
g40 = f("in_pb") & ~col
g179 = f("in_pc") & ~col
D1 = f("in_d1") & col
D2 = f("in_d2") & col
OFFc = f("in_off") & col
OFFg = f("in_off") & ~col
V1P = f("in_v1p") & col
TMA = f("in_tm_add")
V20B = f("in_v20b") & ~f("in_v20a")
SEL = f("v20_sel850")
DEM96 = f("in_tm_dem96")
DEM31 = f("in_tm_dem31")
H1 = f("in_h1") & col
H3 = f("in_h3") & col
NORULE = f("in_norule")
anyup = np.zeros(len(atoms), bool)
for u in L.UPLOADS:
    anyup |= L.upload_mask(u)
anyup |= TMA
support = (C.astype(int) + PB.astype(int) + OFFc.astype(int))          # three independent-ish model sources on colour
support5 = C.astype(int) + PB.astype(int) + D1.astype(int) + OFFc.astype(int) + P.astype(int) + V1P.astype(int)

SETS = [
    ("V992 colour v20 (in FINAL)", V),
    ("G246 gray (in FINAL)", G),
    ("  Gm87 gray model", Gm),
    ("  Gr159 gray rule", Gr),
    ("TM121 teammate adds (in FINAL)", TM),
    ("  TMc111 colour", TMc),
    ("  TMg10 gray", TMg),
    ("D120 tdemote batch (in FINAL)", Dm),
    ("X187 v20 ranks>850 (not in FINAL)", Xx),
    ("v20b_131 = V20b_union - V20a", V20B),
    ("  v20b_131 not in FINAL", V20B & ~FIN),
    ("C337 cliff_safe colour", C),
    ("  C & V (model and v20 agree)", C & V),
    ("  C - V (model only)", C & ~V),
    ("  C - V not in FINAL", C & ~V & ~FIN),
    ("V - C (v20 only wrt cliff_safe)", V & ~C),
    ("H2 colour 1475", H2),
    ("  H2 & V", H2 & V),
    ("  H2 - V", H2 & ~V),
    ("  H2 - FINAL", H2 & ~FIN),
    ("V - H2 (v20 picks no model supports)", V & ~H2),
    ("V temporal adds (V - top850)", V & ~SEL),
    ("V top-850", V & SEL),
    ("P150 v2 primary colour", P),
    ("  P & V", P & V),
    ("  P - V", P & ~V),
    ("PB1091 probeB/C colour (OBB>=0.5)", PB),
    ("  PB & V", PB & V),
    ("  PB - V", PB & ~V),
    ("  PB - FINAL", PB & ~FIN),
    ("D1 489 colour (OBB>=0.7)", D1),
    ("  D1 & V", D1 & V),
    ("  D1 - V", D1 & ~V),
    ("  D1 - FINAL", D1 & ~FIN),
    ("D2 2165 colour (OBB>=0.3)", D2),
    ("  D2 - PB (OBB 0.3-0.5)", D2 & ~PB),
    ("  D2 - PB - FINAL", D2 & ~PB & ~FIN),
    ("  D2 - FINAL", D2 & ~FIN),
    ("OFF colour 484 (official baseline, mapped)", OFFc),
    ("  OFF & V", OFFc & V),
    ("  OFF - V", OFFc & ~V),
    ("  OFF - FINAL", OFFc & ~FIN),
    ("V1P 87 colour (v1 primary)", V1P),
    ("gray: g40 (v1 primary gray)", g40),
    ("gray: g139 (probeC gray rescues)", g179 & ~g40),
    ("gray: g179 probeC gray", g179),
    ("gray: Pg194 v2 primary gray", Pg),
    ("gray: OFFg official gray (mapped 111)", OFFg),
    ("gray: OFFg not in FINAL", OFFg & ~FIN),
    ("gray: OFFg & G246", OFFg & G),
    ("tm_add list (193 mapped)", TMA),
    ("  tm_add & V (already in v20)", TMA & V),
    ("  tm_add & G246", TMA & G),
    ("  tm_add gray", TMA & ~col),
    ("tm_dem96 (uniform strict) in FINAL", DEM96 & FIN),
    ("tm_dem31 (three-way) in FINAL", DEM31 & FIN),
    ("H1 - FINAL (not uploaded)", H1 & ~FIN),
    ("H3 - FINAL (not uploaded)", H3 & ~FIN),
    ("FINAL colour by model support(C,PB,OFF)=0", FIN & col & (support == 0)),
    ("FINAL colour support=1", FIN & col & (support == 1)),
    ("FINAL colour support=2", FIN & col & (support == 2)),
    ("FINAL colour support=3", FIN & col & (support == 3)),
    ("outside FINAL colour support>=1", ~FIN & col & (support >= 1)),
    ("outside FINAL colour support=1", ~FIN & col & (support == 1)),
    ("outside FINAL colour support=2", ~FIN & col & (support == 2)),
    ("outside FINAL colour support=3", ~FIN & col & (support == 3)),
    ("outside FINAL colour support5>=3", ~FIN & col & (support5 >= 3)),
    ("outside FINAL colour support5>=4", ~FIN & col & (support5 >= 4)),
    ("outside FINAL colour: ever a hotspot in any upload", ~FIN & col & anyup),
    ("colour never a hotspot in any upload", col & ~anyup),
    ("gray never a hotspot in any upload", ~col & ~anyup),
    ("ALL colour modules (Hc mass)", col),
    ("ALL gray modules (Hg mass)", ~col),
    ("FINAL all 1359", FIN),
    ("gray in FINAL 256", FIN & ~col),
    ("gray ever hotspot, not in FINAL", ~col & anyup & ~FIN),
]
# every upload-level atom with n >= 10 (merge refinement atoms)
for pat, g in atoms.groupby("pat_up"):
    if g.n.sum() >= 10 and g[["in_cs", "in_h2", "in_v20a", "in_final", "in_n1100", "in_v2p", "in_v1p", "in_pb", "in_pc", "in_d1", "in_d2", "in_off", "in_tm_add"]].iloc[0].any():
        m = (atoms.pat_up == pat).to_numpy()
        r = g.iloc[0]
        tags = [c[3:] for c in cfg_cols if r[c]] if (cfg_cols := ["in_cs", "in_h2", "in_v20a", "in_tdem", "in_grayn", "in_final", "in_n1100", "in_v2p", "in_v1p", "in_pb", "in_pc", "in_d1", "in_d2", "in_off", "in_tm_add"]) else []
        SETS.append((f"atom[{'col' if r['col'] else 'gray'}] " + "+".join(tags), m))

SETTINGS = [
    ("N1", dict(tier=1)),
    ("N2", dict(tier=2)),
    ("N3", dict(tier=3)),
    ("R3", dict(tier=3, eps=0.01)),
    ("C3", dict(tier=3, eps=0.01, cap=0.975)),
    ("D3", dict(tier=3, eps=0.01, samp=(0.7, 2.0, 1.64))),
]


def maxent(tier=2):
    """max-entropy mass per atom subject to the (central) upload equations; ref + v1 families with kappa=1."""
    ups = [u for u in L.UPLOADS if u["fam"] in (("ref",) if tier == 1 else ("ref", "v1"))]
    masks = [L.upload_mask(u).astype(float) for u in ups]
    Fv = np.array([u["F"] for u in ups]); Nv = np.array([u["N"] for u in ups], float)
    sig = np.array([0.5 * 10 ** (-u["dec"]) for u in ups])
    Mx = np.stack(masks)
    x0 = np.concatenate([0.2 * n, [1432.0]])

    def obj(x):
        S = np.clip(x[:-1], 1e-9, n - 1e-9)
        Hp = x[-1]
        p = S / n
        ent = -(n * (p * np.log(p) + (1 - p) * np.log(1 - p))).sum()
        res = (2 * Mx @ S - Fv * (Nv + Hp)) / (sig * (Nv + Hp))      # residual in units of the rounding half-width
        pen = 0.5 * (res ** 2).sum()
        tot = max(0.0, S.sum() - Hp)
        g_ent = -(np.log(p) - np.log(1 - p))
        g = np.zeros_like(x)
        w = res / (sig * (Nv + Hp))
        g[:-1] = -g_ent * 1e-3 + (2 * Mx.T @ w)
        g[-1] = (-(Fv * w)).sum() - ((res ** 2) / (Nv + Hp)).sum()
        val = -ent * 1e-3 + pen + 1e3 * tot ** 2
        g[:-1] += 2e3 * tot
        g[-1] += -2e3 * tot
        return val, g

    b = [(1e-6, ni - 1e-6) for ni in n] + [(500.0, 5000.0)]
    r = minimize(obj, x0, jac=True, bounds=b, method="L-BFGS-B", options=dict(maxiter=20000, maxfun=200000, ftol=1e-15, gtol=1e-10))
    S = r.x[:-1]
    res = (2 * Mx @ S - Fv * (Nv + r.x[-1])) / (sig * (Nv + r.x[-1]))
    return S, r.x[-1], res, [u["name"] for u in ups]


if __name__ == "__main__":
    t0 = time.time()
    models = {}
    for name, kw in SETTINGS:
        m = L.Model(**kw)
        ok = m.feasible()
        models[name] = m if ok else None
        hp = m.minmax(var=m.iH) if ok else (np.nan, np.nan)
        print(f"setting {name}: feasible={ok}  H' in [{hp[0]:.2f}, {hp[1]:.2f}]")
    # smallest feasible cap (mean s of TPs) under N3 / R3
    for nm, kw in (("N3", dict(tier=3)), ("R3", dict(tier=3, eps=0.01))):
        lo, hi = 0.5, 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if L.Model(cap=mid, **kw).feasible():
                hi = mid
            else:
                lo = mid
        print(f"smallest feasible cap under {nm}: {hi:.4f}")
    Sme, Hme, res, names = maxent(2)
    print("maxent: H' = %.2f ; residuals (in rounding half-widths):" % Hme)
    for nm, rr in zip(names, res):
        print(f"   {nm:48s} {rr:+.3f}")
    rows = []
    for name, mask in SETS:
        nn = float(n[mask].sum())
        if nn == 0:
            continue
        row = dict(set=name, n=int(nn), n_final=int(n[mask & FIN].sum()), me=float(Sme[mask].sum()))
        for sn, m in models.items():
            if m is None:
                row[sn + "_lo"] = row[sn + "_hi"] = np.nan
                continue
            lo, hi = m.minmax(mask=mask)
            row[sn + "_lo"], row[sn + "_hi"] = lo, hi
        rows.append(row)
    B = pd.DataFrame(rows)
    B.to_csv(f"{D.WS}/bounds.csv", index=False)
    Hrow = {sn: (m.minmax(var=m.iH) if m is not None else (np.nan, np.nan)) for sn, m in models.items()}
    json.dump(dict(H=Hrow, H_maxent=Hme, break_even=L.BE), open(f"{D.WS}/bounds_H.json", "w"), indent=1)
    pd.set_option("display.width", 320); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 60)
    show = B.copy()
    for sn in models:
        show[sn] = [f"{lo / nn * 100:5.1f}-{hi / nn * 100:5.1f}" if np.isfinite(lo) else "infeasible" for lo, hi, nn in zip(B[sn + "_lo"], B[sn + "_hi"], B.n)]
        show[sn + "_mass"] = [f"{lo:6.1f}-{hi:6.1f}" if np.isfinite(lo) else "" for lo, hi in zip(B[sn + "_lo"], B[sn + "_hi"])]
    show["me%"] = (B.me / B.n * 100).round(1)
    print("\nBounds on hit rate (%% of boxes, in s-mass units; break-even %.2f %%)" % (L.BE * 100))
    print(show[["set", "n", "n_final", "N1", "N2", "N3", "R3", "C3", "D3", "me%"]].to_string(index=False))
    print("\nMass bounds")
    print(show[["set", "n", "N1_mass", "N3_mass", "R3_mass", "D3_mass"]].head(80).to_string(index=False))
    print("sec", round(time.time() - t0, 1))
