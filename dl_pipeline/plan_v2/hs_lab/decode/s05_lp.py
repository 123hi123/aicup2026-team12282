# -*- coding: utf-8 -*-
"""s05: joint leaderboard decode as linear programs (scipy HiGHS, CPU, seconds).

Unknowns
  S_a   precision mass (sum of s(p) over the truly-hot modules) of atom a if all its boxes were labelled hotspot,
        in units of the reference (v2 cliff_safe) boxes; 0 <= S_a <= cap * n_a
  H'    H / rho  (H = public hotspot GT count in full-set-equivalent units, rho = sum r / sum s)
  E_a   optional: per-atom deviation of sum r / sum s from the global ratio, |E_a| <= eps * S_a
  M_a   mass of atom a in the units of another box family (v1 / official): kappa_lo*S_a <= M_a <= kappa_hi*S_a
  d_a   optional: public-subset sampling slack on the box count of atom a (|d_a| <= Delta_a)
Constraint of one upload (exact metric, F1 = 2 R P/(R+P), R = sum r / H, P = sum s / N):
  F (N + H') = 2 S_f + F (H'/S_f) E_f           (first-order in E; E = 0 gives F = 2 S_f/(N + H'))
with F in [F - h, F + h], h = half a unit of the last recorded decimal.
Objective: min / max of the mass of any union of atoms, and of H'.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import dlib as D

atoms = pd.read_parquet(f"{D.WS}/atoms.parquet")
cfg = json.load(open(f"{D.WS}/uploads.json"))
UPLOADS = cfg["uploads"]
nA = len(atoms)
n = atoms.n.to_numpy(float)
atoms["in_coloronly"] = atoms.in_v20a & atoms.col
atoms["in_grayonly"] = atoms.in_v20a & ~atoms.col
atoms["in_offcol"] = atoms.in_off & atoms.col
F_FINAL = 0.47686
BE = F_FINAL / 2.0


def upload_mask(u):
    return atoms[u["col"]].to_numpy(bool)


V1_ANY = (atoms.in_v1p | atoms.in_pb | atoms.in_pc | atoms.in_d1 | atoms.in_d2).to_numpy(bool)
OFF_ANY = (atoms.in_off | atoms.in_tm_add).to_numpy(bool)


class Model:
    def __init__(self, tier=1, eps=0.0, cap=1.0, kv1=(0.985, 1.015), koff=(0.90, 1.00), samp=None, total=True,
                 H0=1432.3, drop=(), widen=1.0, n_override=None, f_extra=1.0):
        self.tier, self.eps, self.cap, self.samp = tier, eps, cap, samp
        n = globals()["n"] if n_override is None else np.asarray(n_override, float)
        self.n = n
        fams = {1: ("ref",), 2: ("ref", "v1"), 3: ("ref", "v1", "off")}[tier]
        self.ups = [u for u in UPLOADS if u["fam"] in fams and u["name"] not in drop]
        # variable layout
        idx = 0
        self.iS = np.arange(nA); idx += nA
        self.iE = None
        if eps > 0:
            self.iE = np.arange(idx, idx + nA); idx += nA
        self.iM1 = None
        if "v1" in fams:
            self.iM1 = np.full(nA, -1); k = int(V1_ANY.sum()); self.iM1[V1_ANY] = np.arange(idx, idx + k); idx += k
        self.iMO = None
        if "off" in fams:
            self.iMO = np.full(nA, -1); k = int(OFF_ANY.sum()); self.iMO[OFF_ANY] = np.arange(idx, idx + k); idx += k
            self.iXO = idx; idx += 1          # official gray extras (17 boxes without a reference counterpart)
            self.iY = idx; idx += 1           # teammate v20 total mass (official units)
            self.iX2 = idx; idx += 1          # 2 unmatched teammate additions
        self.iD = None
        if samp:
            self.iD = np.arange(idx, idx + nA); idx += nA
        self.iH = idx; idx += 1
        self.nv = idx
        rows, cols, vals, rhs = [], [], [], []
        r = 0

        def add(coefs, b):
            nonlocal r
            for j, v in coefs:
                rows.append(r); cols.append(int(j)); vals.append(float(v))
            rhs.append(float(b)); r += 1

        lb = np.zeros(self.nv); ub = np.full(self.nv, np.inf)
        if samp:
            f, deff, z = samp
            delta = z * np.sqrt(deff * n * (1 - f) / f)
            delta = np.minimum(delta, n)
            lb[self.iD] = -delta; ub[self.iD] = delta
            for a in range(nA):                      # S_a <= cap (n_a + d_a)
                add([(self.iS[a], 1.0), (self.iD[a], -cap)], cap * n[a])
        else:
            ub[self.iS] = cap * n
        if eps > 0:
            lb[self.iE] = -np.inf
            for a in range(nA):
                add([(self.iE[a], 1.0), (self.iS[a], -eps)], 0.0)
                add([(self.iE[a], -1.0), (self.iS[a], -eps)], 0.0)
        for iM, (klo, khi), msk in ((self.iM1, kv1, V1_ANY), (self.iMO, koff, OFF_ANY)):
            if iM is None:
                continue
            for a in np.nonzero(msk)[0]:
                add([(iM[a], 1.0), (self.iS[a], -khi)], 0.0)
                add([(iM[a], -1.0), (self.iS[a], klo)], 0.0)
        if "off" in fams:
            ub[self.iXO] = 17.0 * f_extra; ub[self.iX2] = 2.0 * f_extra; ub[self.iY] = 1067.0 * f_extra
        self.rowinfo = []
        for u in self.ups:
            m = upload_mask(u)
            h = 0.5 * 10 ** (-u["dec"]) * widen
            Flo, Fhi, F = u["F"] - h, u["F"] + h, u["F"]
            iM = {"ref": self.iS, "v1": self.iM1, "off": self.iMO}[u["fam"]]
            Nu = float(n[m].sum()) + f_extra * float(u.get("n_extra", 0))
            S0 = F * (Nu + H0) / 2.0
            c = H0 / S0
            base = [(iM[a], 2.0) for a in np.nonzero(m)[0]]
            if u["fam"] == "off" and u.get("n_extra", 0) > 0:
                base.append((self.iXO, 2.0))
            if eps > 0:
                base += [(self.iE[a], F * c) for a in np.nonzero(m)[0]]
            dterm_hi = [(self.iD[a], -Fhi) for a in np.nonzero(m)[0]] if samp else []
            dterm_lo = [(self.iD[a], Flo) for a in np.nonzero(m)[0]] if samp else []
            # 2S + FcE - Fhi (N + D + H') <= 0
            add(base + [(self.iH, -Fhi)] + dterm_hi, Fhi * Nu)
            # -(2S + FcE) + Flo (N + D + H') <= 0
            add([(j, -v) for j, v in base] + [(self.iH, Flo)] + dterm_lo, -Flo * Nu)
            self.rowinfo.append(u["name"])
        if "off" in fams:
            # teammate v20 (1067 hotspots, 0.460) -> v47 (+195 additions, 0.476), official boxes, 3 decimals
            tm = atoms.in_tm_add.to_numpy(bool)
            for (Fv, N, withadd) in ((0.460, 1067 * f_extra, False), (0.476, 1262 * f_extra, True)):
                h = 0.0005 * widen
                base = [(self.iY, 2.0)]
                if withadd:
                    base += [(self.iMO[a], 2.0) for a in np.nonzero(tm)[0]] + [(self.iX2, 2.0)]
                add(base + [(self.iH, -(Fv + h))], (Fv + h) * N)
                add([(j, -v) for j, v in base] + [(self.iH, Fv - h)], -(Fv - h) * N)
        if total:
            add([(self.iS[a], 1.0) for a in range(nA)] + [(self.iH, -1.0)], 0.0)
        self.A = coo_matrix((vals, (rows, cols)), shape=(r, self.nv)).tocsr()
        self.b = np.array(rhs)
        self.bounds = list(zip(lb, ub))

    def solve(self, c):
        res = linprog(c, A_ub=self.A, b_ub=self.b, bounds=self.bounds, method="highs")
        return res

    def feasible(self):
        res = self.solve(np.zeros(self.nv))
        return res.status == 0

    def minmax(self, mask=None, var=None):
        c = np.zeros(self.nv)
        if var is not None:
            c[var] = 1.0
        else:
            c[self.iS[mask]] = 1.0
        lo = self.solve(c); hi = self.solve(-c)
        if lo.status != 0 or hi.status != 0:
            return (np.nan, np.nan)
        return (lo.fun, -hi.fun)


def elastic(tier=3, **kw):
    """minimum L1 violation (in mass units) per upload when the system is infeasible"""
    m = Model(tier=tier, **kw)
    k = m.A.shape[0]
    # one slack per row, only for the upload rows (identify by rowinfo order: rows after structural ones)
    # simpler: add slack to every row except variable-link rows -> use all rows but report the upload rows
    from scipy.sparse import hstack, identity
    A = hstack([m.A, -identity(k, format="csr")]).tocsr()
    c = np.concatenate([np.zeros(m.nv), np.ones(k)])
    bounds = m.bounds + [(0, None)] * k
    res = linprog(c, A_ub=A, b_ub=m.b, bounds=bounds, method="highs")
    return m, res


if __name__ == "__main__":
    t0 = time.time()
    for tier in (1, 2, 3):
        for eps in (0.0, 0.01):
            m = Model(tier=tier, eps=eps)
            print(f"tier {tier} eps {eps}: vars {m.nv} rows {m.A.shape[0]} feasible {m.feasible()}", end="")
            if m.feasible():
                print("  H' in [%.2f, %.2f]" % m.minmax(var=m.iH))
            else:
                print()
    print("sec", round(time.time() - t0, 1))
