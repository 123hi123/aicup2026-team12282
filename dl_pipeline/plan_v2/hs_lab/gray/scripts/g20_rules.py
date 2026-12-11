# -*- coding: utf-8 -*-
"""Teammate v59 rules (crossbar / single-module reflection / shared halo / mask-and-recheck) re-implemented from the
written description, evaluated on train gray IR GT modules; flags are also written for the gray test modules.
Readings:  A = trimmed crop (3 px / 5 px) + max as 'brightest',  B = untrimmed crop + max,  C = trimmed + P99.5.
           comp = connected component holding the brightest pixel (default),  tot = whole thresholded mask.
"""
import os, sys, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')


def shared_halo(df, hx='hx_r', hy='hy_r', dist_frac=0.5, z_other=1.0, zcol='peak_z'):
    """flag[i] = another module j of the same image with peak_z_j >= z_other whose halo centre lies within
    dist_frac * short side(i) of i's halo centre. Returns flag, nearest qualifying distance / short side."""
    flag = np.zeros(len(df), bool); rel = np.full(len(df), np.inf)
    for key, idx in df.groupby('key', sort=False).indices.items():
        if len(idx) < 2: continue
        x = df[hx].values[idx]; y = df[hy].values[idx]; z = df[zcol].values[idx]; s = df['short_px'].values[idx]
        d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
        np.fill_diagonal(d, np.inf)
        ok = (z >= z_other)[None, :] & np.isfinite(d)
        d2 = np.where(ok, d, np.inf)
        dm = d2.min(1)
        rel[idx] = dm / np.maximum(s, 1e-6)
        flag[idx] = dm <= dist_frac * s
    return flag, rel


def add_rules(df, reading='A', area='comp', halo='r', cb=(0.30, 0.20), rf=(0.05, 1.5), sh=(0.5, 1.0)):
    a06 = df[f'{reading}06_a'] if area == 'comp' else df[f'{reading}06_atot']
    a03 = df[f'{reading}03_a'] if area == 'comp' else df[f'{reading}03_atot']
    out = pd.DataFrame(index=df.index)
    out['crossbar'] = (df[f'{reading}06_h'] > cb[0]) & (df[f'{reading}06_w'] <= cb[1])
    out['reflect'] = (a06 > rf[0]) & ((a03 / a06) > rf[1])
    fl, rel = shared_halo(df, 'hx_' + halo, 'hy_' + halo, sh[0], sh[1])
    out['halo'] = fl
    out['halo_rel'] = rel
    out['any'] = out.crossbar | out.reflect | out.halo
    return out


def base_rule(df, thr=2.0):
    """teammate R1 + R2 + R3 (v46 hotspot_rules.decide)."""
    uni = df.uniform_z.notna() & (df.uniform_z < 0.64)
    return (df.black <= 0.5) & df.peak_z.notna() & (df.peak_z >= thr) & ~uni


def recheck(df, flagged, reading='A', r4='mad'):
    """mask-and-recheck: on the rest of the module, R1 (z vs the 16 neighbours >= 2.0) and R4 (vs itself, z >= 1.5)."""
    pk = df[f'{reading}_rest_peak']; md = df[f'{reading}_rest_med']
    z1 = (pk - df.nb_med) / df.nb_scale
    if r4 == 'mad':
        z4 = (pk - md) / np.maximum(1.4826 * df[f'{reading}_rest_mad'], 1.0)
    elif r4 == 'std':
        z4 = (pk - md) / np.maximum(df[f'{reading}_rest_std'], 1.0)
    elif r4 == 'dself_nb':     # own (peak - median) vs the neighbours' spread of peaks
        z4 = (pk - md) / df.nb_scale
    else:
        raise ValueError(r4)
    return flagged & (z1 >= 2.0) & (z4 >= 1.5)


def main():
    tr = pd.read_parquet(D + 'feats_train.parquet'); te = pd.read_parquet(D + 'feats_test.parquet')
    tr['hot'] = tr.label == 'hotspot'
    G = sorted(tr.group.unique())
    print('train modules', len(tr), 'hot', int(tr.hot.sum()), '| test gray modules', len(te), 'hot(pred)', int((te.label == 'hotspot').sum()))
    print(tr.groupby('group').agg(imgs=('key', 'nunique'), mods=('key', 'size'), hot=('hot', 'sum')).T.to_string())

    # ---------------- base rules (R1+R2+R3 of the v46 package) on all train groups
    b = base_rule(tr)
    print('\n== teammate base rule R1(z16>=2)+R2+R3 on train (their R1-R5 claim: TP 426 / FP 466, 231 FP in G05-G12)')
    tp = int((b & tr.hot).sum()); fp = int((b & ~tr.hot).sum()); fn = int((~b & tr.hot).sum())
    print(f'   all: TP {tp} FP {fp} FN {fn} F1 {2*tp/(2*tp+fp+fn):.3f} | FP in G05-G12: {int((b & ~tr.hot & ~tr.group.isin(["G01","G02","G03","G04"])).sum())}')
    print(pd.DataFrame({'TP': (b & tr.hot).groupby(tr.group).sum(), 'FP': (b & ~tr.hot).groupby(tr.group).sum(),
                        'FN': (~b & tr.hot).groupby(tr.group).sum(), 'imgs': tr.groupby('group').key.nunique()}).T.to_string())
    r1 = tr.peak_z.notna() & (tr.peak_z >= 2.0)
    print('   R1 only: TP', int((r1 & tr.hot).sum()), 'FP', int((r1 & ~tr.hot).sum()))

    # ---------------- the three rules, default reading
    res = {}
    print('\n== three rules on train: GT hotspots flagged / normal modules flagged')
    rows = []
    for reading in 'ABC':
        for area in ('comp', 'tot'):
            for halo in ('r', 'i'):
                R = add_rules(tr, reading, area, halo)
                res[(reading, area, halo)] = R
                row = dict(reading=reading, area=area, halo=halo)
                for c in ('crossbar', 'reflect', 'halo', 'any'):
                    row[f'hot_{c}'] = int((R[c] & tr.hot).sum())
                    row[f'norm_{c}%'] = round(100 * (R[c] & ~tr.hot).sum() / (~tr.hot).sum(), 2)
                # on the base-rule false positives / true positives (what the teammate's table counts)
                for c in ('crossbar', 'reflect', 'halo', 'any'):
                    row[f'FP_{c}'] = int((R[c] & b & ~tr.hot).sum()); row[f'TP_{c}'] = int((R[c] & b & tr.hot).sum())
                rows.append(row)
    T = pd.DataFrame(rows)
    print(T.to_string(index=False))
    T.to_csv(D + 'rules_train_readings.csv', index=False)

    # default reading used below: pick the one closest to the teammate's claims (reported in REPORT), keep A/comp/r
    for (reading, area, halo) in (('A', 'comp', 'r'), ('B', 'comp', 'r'), ('A', 'tot', 'r')):
        R = res[(reading, area, halo)]
        print(f'\n== reading {reading}/{area}/{halo}: share of NORMAL modules flagged, per group (%)')
        t = pd.DataFrame({c: (R[c] & ~tr.hot).groupby(tr.group).sum() / (~tr.hot).groupby(tr.group).sum() * 100 for c in ('crossbar', 'reflect', 'halo', 'any')}).round(2)
        t['n_norm'] = (~tr.hot).groupby(tr.group).sum()
        t['hot_any'] = (R['any'] & tr.hot).groupby(tr.group).sum(); t['n_hot'] = tr.hot.groupby(tr.group).sum()
        print(t.T.to_string())
        print('   sequential removal on base-rule FPs (teammate: 466 -> 431 -> 399 -> 379; TP deleted 0):')
        fpm = b & ~tr.hot; tpm = b & tr.hot
        k1 = R.crossbar; k2 = R.reflect & ~k1; k3 = R.halo & ~k1 & ~k2
        print(f'      FP {int(fpm.sum())} -> -{int((fpm&k1).sum())} -> -{int((fpm&k2).sum())} -> -{int((fpm&k3).sum())} = {int((fpm & ~R["any"]).sum())}'
              f' | TP {int(tpm.sum())} -> -{int((tpm&k1).sum())} -> -{int((tpm&k2).sum())} -> -{int((tpm&k3).sum())} = {int((tpm & ~R["any"]).sum())}')
        for r4 in ('mad', 'std', 'dself_nb'):
            rk = recheck(tr, R['any'] & b, reading if reading in 'AB' else 'A', r4)
            print(f'      recheck({r4}): rescued FP {int((rk & ~tr.hot).sum())} TP {int((rk & tr.hot).sum())}')
        # all 444 GT hotspots (not only base-rule TPs)
        print('   of ALL 444 GT hotspots flagged: crossbar', int((R.crossbar & tr.hot).sum()), 'reflect', int((R.reflect & tr.hot).sum()),
              'halo', int((R.halo & tr.hot).sum()), 'any', int((R['any'] & tr.hot).sum()),
              '| per group any:', (R['any'] & tr.hot).groupby(tr.group).sum()[lambda s: s > 0].to_dict())

    # ---------------- threshold sensitivity (teammate's safety margins)
    print('\n== sensitivity, reading A/comp/r: #GT hotspots flagged (all 444) / #base FPs flagged')
    for hh in (0.3, 0.4, 0.5, 0.6):
        for ww in (0.15, 0.20, 0.25):
            m = (tr.A06_h > hh) & (tr.A06_w <= ww)
            print(f'   crossbar h>{hh} w<={ww}: hot {int((m & tr.hot).sum())}  baseFP {int((m & b & ~tr.hot).sum())}  normal% {100*(m & ~tr.hot).mean():.2f}')
    for amin in (0.02, 0.03, 0.05, 0.08):
        for rr in (1.3, 1.5, 2.0):
            m = (tr.A06_a > amin) & (tr.A03_a / tr.A06_a > rr)
            print(f'   reflect a>{amin} ratio>{rr}: hot {int((m & tr.hot).sum())}  baseFP {int((m & b & ~tr.hot).sum())}  normal% {100*(m & ~tr.hot).mean():.2f}')
    for dfrac in (0.3, 0.5, 0.7, 1.0):
        for zo in (0.5, 1.0, 2.0):
            fl, _ = shared_halo(tr, 'hx_r', 'hy_r', dfrac, zo)
            print(f'   halo d<={dfrac} z_other>={zo}: hot {int((fl & tr.hot).sum())}  baseFP {int((fl & b & ~tr.hot).sum())}  normal% {100*(fl & ~tr.hot).mean():.2f}')

    # ---------------- write flags (default reading A/comp/r + B/comp/r) for train and test
    for name, df in (('train', tr), ('test', te)):
        out = df[['key', 'obj', 'label']].copy()
        out['base'] = base_rule(df).values
        for (reading, area, halo) in (('A', 'comp', 'r'), ('B', 'comp', 'r'), ('A', 'tot', 'r'), ('C', 'comp', 'r'), ('A', 'comp', 'i')):
            R = add_rules(df, reading, area, halo)
            tag = f'{reading}{area[0]}{halo}'
            for c in ('crossbar', 'reflect', 'halo', 'any'):
                out[f'{tag}_{c}'] = R[c].values
            out[f'{tag}_halo_rel'] = R['halo_rel'].values
            if reading in 'AB':
                for r4 in ('mad', 'std', 'dself_nb'):
                    out[f'{tag}_rescue_{r4}'] = recheck(df, R['any'], reading, r4).values
        out.to_parquet(D + f'rules_{name}.parquet', index=False)
    te_n = te.label != 'hotspot'
    Rt = add_rules(te, 'A', 'comp', 'r')
    print('\n== test gray: share of predicted-NORMAL modules flagged (teammate: 15.4% test vs 13% train, "reflection rules")')
    for c in ('crossbar', 'reflect', 'halo', 'any'):
        print(f'   {c}: test normal {100*(Rt[c] & te_n).sum()/te_n.sum():.2f}%   train normal {100*(res[("A","comp","r")][c] & ~tr.hot).sum()/(~tr.hot).sum():.2f}%')


if __name__ == '__main__':
    main()
