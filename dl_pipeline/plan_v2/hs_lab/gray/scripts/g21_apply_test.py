# -*- coding: utf-8 -*-
"""Apply the re-implemented teammate rules to OUR gray hotspot boxes of the FINAL file; bound the effect of removal."""
import os, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
te = pd.read_parquet(D + 'feats_test.parquet'); R = pd.read_parquet(D + 'rules_test.parquet')
assert (te.key.values == R.key.values).all() and (te.obj.values == R.obj.values).all()
B = json.load(open('/tmp/batches.json'))
bat = {}
for name in ('rule_gray_159', 'model_gray_87', 'tmhot_121'):
    for k, idxs in B[name].items():
        for i in idxs:
            bat[(k, i)] = name
te['batch'] = [bat.get((k, o), '') for k, o in zip(te.key, te.obj)]
hot = te.label == 'hotspot'
te.loc[hot & (te.batch == 'tmhot_121'), 'batch'] = 'tm_gray_10'
print('gray hot boxes by batch:', te[hot].batch.value_counts().to_dict())
assert (te[hot].batch != '').all()
T, P, H = 666.0, 1359.0, 1432.0
HIT = {'rule_gray_159': 0.147, 'model_gray_87': 0.132, 'tm_gray_10': 0.428}
NB = {'rule_gray_159': 159, 'model_gray_87': 87, 'tm_gray_10': 10}
F0 = 2 * T / (P + H)
print(f'baseline F = {F0:.5f} (T {T}, P {P}, H {H})')

def bounds(sel, name):
    """sel: boolean mask over te rows (hot boxes to remove)."""
    n = {b: int((sel & hot & (te.batch == b)).sum()) for b in NB}
    ntot = sum(n.values())
    tp_tot = {b: HIT[b] * NB[b] for b in NB}
    best = 0.0
    neutral = sum(n[b] * HIT[b] for b in NB)
    worst = sum(min(n[b], tp_tot[b]) for b in NB)
    # best case additionally limited: the unflagged boxes of a batch cannot hold more TPs than their count
    best = sum(max(0.0, tp_tot[b] - (NB[b] - n[b])) for b in NB)
    out = dict(name=name, n=ntot, **{f'n_{b.split("_")[0]}': n[b] for b in NB})
    for tag, t in (('best', best), ('neutral', neutral), ('worst', worst)):
        out[f'dF_{tag}'] = round(2 * (T - t) / (P + H - ntot) - F0, 5)
        out[f'tp_{tag}'] = round(t, 1)
    return out

rows = []
for tag in ('Acr', 'Bcr', 'Atr', 'Ccr', 'Aci'):
    for c in ('crossbar', 'reflect', 'halo', 'any'):
        rows.append(bounds(R[f'{tag}_{c}'].values, f'{tag}_{c}'))
    if tag in ('Acr', 'Bcr'):
        for r4 in ('mad', 'std', 'dself_nb'):
            rows.append(bounds((R[f'{tag}_any'] & ~R[f'{tag}_rescue_{r4}']).values, f'{tag}_any_minus_rescue_{r4}'))
rows.append(bounds(~R['base'].values, 'NOT teammate base rule (R1+R2+R3)'))
rows.append(bounds(hot.values & (te.batch == 'rule_gray_159').values, 'all rule_gray_159'))
rows.append(bounds(hot.values & (te.batch == 'model_gray_87').values, 'all model_gray_87'))
rows.append(bounds(hot.values, 'all gray 256'))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(D + 'apply_test_bounds.csv', index=False)

print('\n== flags per batch (reading A/comp/r), and base rule status')
h = te[hot].copy(); Rh = R[hot.values]
for c in ('Acr_crossbar', 'Acr_reflect', 'Acr_halo', 'Acr_any', 'base'):
    h[c] = Rh[c].values
print(h.groupby('batch')[['Acr_crossbar', 'Acr_reflect', 'Acr_halo', 'Acr_any', 'base']].agg(['sum', 'mean']).round(3).to_string())
print('\n== our gray hot boxes: teammate-feature distributions per batch')
h['dself'] = h.peak - h.med
print(h.groupby('batch')[['peak_z', 'uniform_z', 'dself', 'A06_a', 'A06_h', 'A06_w', 'n_mod', 'short_px', 'long_px', 'black']].describe().T.round(2).to_string())
print('\n== all gray test modules: how many pass the teammate base rule', int(R.base.sum()), 'of', len(R), '| of our hot boxes', int((R.base & hot.values).sum()))
print('   base-rule modules not flagged by any of the 3 rules:', int((R.base & ~R.Acr_any).sum()), '| of which our hot boxes:', int((R.base & ~R.Acr_any & hot.values).sum()))
h[['key', 'obj', 'batch', 'reason', 'peak_z', 'uniform_z', 'Acr_crossbar', 'Acr_reflect', 'Acr_halo', 'Acr_any', 'base']].to_parquet(D + 'gray_hot_flags.parquet', index=False)
