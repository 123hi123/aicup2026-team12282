# -*- coding: utf-8 -*-
"""Hotspot ranker on v20 module features (CPU, sklearn).  A new model, not the crop CNN.

Why: the crop CNN learnt "what a hotspot looks like in PVF-10's plants" and failed the
real-test batch ordering.  The v20 tabular features (peak / wpeak / neighbour robust z)
are already scene-relative and domain-invariant; a learned combination + scene context
can be better than the hand rule, and it is cheap enough to gate on the known real-test
batches before spending an upload.

Train : plan_v2/cache/v20/feats_train_sim.parquet   (G01-G04, hot label)
Test  : plan_v2/cache/v20/feats_test_official.parquet
Gate  : /tmp/batches.json  (batch -> {key: [obj]}) + decoded hit rates

Run on biglaptop:  ~/aicup/.venv/bin/python plan_v2/src/hotrank_train.py
"""
import json
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

CACHE = '/home/joe/aicup/plan_v2/cache/v20/'
OUT = '/home/joe/aicup/plan_v2/diagnostics/hotrank/'
BATCHES = '/tmp/batches.json'
BASE_FEATS = ['peak', 'wpeak', 'wpeak_k', 'n_px']


def add_feats(df):
    df = df.reset_index(drop=True).sort_values('key', kind='stable').reset_index(drop=True)
    df['wpeak_k'] = df['wpeak_k_scored_first']
    for f in BASE_FEATS:
        g = df.groupby('key')[f]
        df[f + '_pct'] = g.rank(pct=True)
        med = g.transform('median')
        sd = g.transform('std')
        sd = sd.where(sd > 1e-9, 1.0)
        df[f + '_z'] = (df[f] - med) / sd
        df[f + '_rmed'] = df[f] / (med.abs() + 1e-6)
    v_all = {f: df[f].to_numpy(float) for f in ['peak', 'wpeak']}
    xy_all = df[['cx', 'cy']].to_numpy(float)
    for f in ['peak', 'wpeak']:
        km = np.zeros(len(df))
        kd = np.zeros(len(df))
        v = v_all[f]
        for _, ix in df.groupby('key', sort=False).indices.items():
            m = len(ix)
            if m <= 1:
                continue
            k = min(9, m)
            nn = NearestNeighbors(n_neighbors=k).fit(xy_all[ix])
            _, ni = nn.kneighbors(xy_all[ix])
            if k > 1:
                ni = ni[:, 1:]
            nb = v[ix][ni]
            km[ix] = v[ix] - nb.mean(1)
            kd[ix] = v[ix] - np.median(nb, 1)
        df[f + '_kmean'] = km
        df[f + '_kmed'] = kd
    cxmin = df.groupby('key')['cx'].transform('min')
    cxmax = df.groupby('key')['cx'].transform('max')
    cymin = df.groupby('key')['cy'].transform('min')
    cymax = df.groupby('key')['cy'].transform('max')
    df['cx_n'] = (df['cx'] - cxmin) / (cxmax - cxmin + 1e-6)
    df['cy_n'] = (df['cy'] - cymin) / (cymax - cymin + 1e-6)
    df['d_center'] = np.hypot(df['cx_n'] - 0.5, df['cy_n'] - 0.5)
    df['n_mod'] = df.groupby('key')['obj'].transform('size')
    df['obj_n'] = df['obj'] / df['n_mod']
    df['peak_x_wpeak'] = df['peak'] * df['wpeak'] / 1e4
    df['peak_over_wpeak'] = df['peak'] / (df['wpeak'] + 1e-6)
    df['peak_plus'] = (df['peak_pct'] + df['wpeak_pct']) / 2
    df['peak_min'] = np.minimum(df['peak_pct'], df['wpeak_pct'])
    df['wk_pct'] = df['wpeak_k_pct']
    df['peak_wk'] = df['peak_pct'] * df['wpeak_k_pct']
    df['wpeak_wk'] = df['wpeak_pct'] * df['wpeak_k_pct']
    return df


FEATS = None


def prep(train, test):
    global FEATS
    tr = add_feats(train)
    te = add_feats(test)
    drop = {'key', 'group', 'obj', 'hot', 'label', 'n_pts', 'gpeak',
            'wpeak_k_scored_first', 'wpeak_k_knn_then_drop'}
    FEATS = [c for c in tr.columns if c not in drop and c in te.columns]
    return tr, te


def _clean(X):
    X = np.nan_to_num(X.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return X


def fit_predict(tr, te, seed=0):
    Xtr = _clean(tr[FEATS].to_numpy(float))
    Xte = _clean(te[FEATS].to_numpy(float))
    lo = np.nanmin(Xtr, 0)
    hi = np.nanmax(Xtr, 0)
    mask = hi > lo
    Xtr, Xte = Xtr[:, mask], Xte[:, mask]
    y = tr['hot'].to_numpy(int)
    w = np.where(y == 1, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
    m = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=seed)
    m.fit(Xtr, y, sample_weight=w)
    return m, m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]


def gate(te, score, batches, prec):
    key = te['key'].to_numpy()
    obj = te['obj'].to_numpy()
    idx = {(k, int(o)): i for i, (k, o) in enumerate(zip(key, obj))}
    pct = rankdata(score) / len(score)
    rows = {}
    for name, ks in batches.items():
        v = [pct[idx[(k, int(o))]] for k, os_ in ks.items() for o in os_ if (k, int(o)) in idx]
        rows[name] = float(np.mean(v)) if v else float('nan')
    names = [n for n in prec if n in rows]
    rho = spearmanr([rows[n] for n in names], [prec[n] for n in names]).correlation
    return rows, rho, names


def main():
    os.makedirs(OUT, exist_ok=True)
    tr = pd.read_parquet(CACHE + 'feats_train_sim.parquet')
    te = pd.read_parquet(CACHE + 'feats_test_official.parquet')
    tr, te = prep(tr, te)
    print('train', tr.shape, 'pos', int(tr.hot.sum()), '| test', te.shape, '| feats', len(FEATS))
    print('features:', FEATS)

    # group-aware CV (optimistic on near-duplicate frames, but useful for feature sanity)
    cvs = {}
    for g in sorted(tr.group.unique()):
        a = tr[tr.group != g]
        b = tr[tr.group == g]
        if b.hot.sum() == 0 or b.hot.sum() == len(b):
            continue
        m, _, ps = fit_predict(a, b)
        cvs[g] = {'auc': float(roc_auc_score(b.hot, ps)),
                  'ap': float(average_precision_score(b.hot, ps)),
                  'n_pos': int(b.hot.sum())}
        print('CV', g, cvs[g])

    model, ptr, pte = fit_predict(tr, te, seed=7)
    te = te.copy()
    te['score'] = pte
    te['score_pct'] = rankdata(pte) / len(pte)

    batches = json.load(open(BATCHES))
    prec = {'full_color_992': 0.584, 'tdemote_120': 0.465, 'tmhot_121': 0.428,
            'v20b_131': 0.17, 'rule_gray_159': 0.147, 'model_gray_87': 0.132,
            'v20_extra_187': 0.084}
    rows, rho, names = gate(te, pte, batches, prec)
    print('\nreal-test batch gate: rho=%.3f' % rho)
    for n in names:
        print('  %-16s known=%.3f model=%.3f' % (n, prec[n], rows[n]))

    # what would the model add? top panels by model score, excluding current hotspots
    te['v20_rank'] = te.groupby('key')['score'].rank(ascending=False, method='first')
    panel = te[te.label == 'solar_panel'].sort_values('score', ascending=False)
    print('\ntop panels by model score:')
    print(panel[['key', 'obj', 'score', 'score_pct', 'peak', 'wpeak', 'wpeak_k']].head(15).to_string(index=False))

    te[['key', 'obj', 'label', 'score', 'score_pct', 'peak', 'wpeak', 'wpeak_k',
        'peak_pct', 'wpeak_pct', 'wpeak_k_pct', 'n_mod']].to_parquet(OUT + 'test_scores.parquet')
    json.dump({'cv': cvs, 'gate_rho': rho, 'gate': {n: {'known': prec[n], 'model': rows[n]} for n in names},
               'features': FEATS}, open(OUT + 'report.json', 'w'), indent=1)
    print('\nwrote', OUT)


if __name__ == '__main__':
    main()
