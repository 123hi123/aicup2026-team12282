# Evaluate the moving-glare statistic on train (GT) and list it for the flagged gray test tracks.
import os, json
import numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 200)
D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')
def load(split):
    F = pd.read_parquet(D + f'feats_{split}.parquet'); R = pd.read_parquet(D + f'rules_{split}.parquet'); M = pd.read_parquet(D + f'motion_{split}.parquet')
    T = pd.read_parquet(D + f'tracks2_{split}.parquet')
    for X in (R, M, T): assert (X.key.values == F.key.values).all() and (X.obj.values == F.obj.values).all()
    for c in M.columns[2:]: F[c] = M[c].values
    for c in ('base', 'Acr_crossbar', 'Acr_reflect', 'Acr_halo', 'Acr_any'): F[c] = R[c].values
    for c in ('track', 'scene', 'track_imgs', 'scene_imgs'): F[c] = T[c].values
    F['dself'] = F.peak - F.med
    return F
tr = load('train'); tr['hot'] = tr.label == 'hotspot'
r1 = tr.peak_z >= 2.0
print('== TRAIN, boxes with >=3 moving pairs')
ok = tr.mo_pairs_mv >= 3
for name, m in (('GT hot', tr.hot & ok), ('normal & R1 (z>=2)', ~tr.hot & r1 & ok), ('normal & base rule', ~tr.hot & tr.base & ok), ('normal all', ~tr.hot & ok)):
    s = tr[m]
    print(f'  {name:22s} n {len(s):6d} slip_med q10/50/90: {np.round(s.mo_slip_med.quantile([.1,.5,.9]).values,3)}  fix_frac q10/50/90: {np.round(s.mo_fix_frac.quantile([.1,.5,.9]).values,3)}'
          f'  share slip>0.5: {(s.mo_slip_med>0.5).mean():.3f}  share fix<0.3: {(s.mo_fix_frac<0.3).mean():.3f}')
print('\n  per group: GT hot share with slip>0.5 / normal-R1 share with slip>0.5 (n)')
for g, s in tr[ok].groupby('group'):
    h = s[s.hot]; n = s[~s.hot & (s.peak_z >= 2)]
    print(f'   {g}: hot n {len(h):4d} slip>0.5 {((h.mo_slip_med>0.5).mean() if len(h) else float("nan")):.3f} fix<0.3 {((h.mo_fix_frac<0.3).mean() if len(h) else float("nan")):.3f}'
          f' | normR1 n {len(n):4d} slip>0.5 {((n.mo_slip_med>0.5).mean() if len(n) else float("nan")):.3f} fix<0.3 {((n.mo_fix_frac<0.3).mean() if len(n) else float("nan")):.3f}')
# thresholds: how many GT hot would a glare rule delete vs base-rule FPs
print('\n  glare rule = (mo_pairs_mv>=3) & (mo_fix_frac < a) & (mo_slip_med > b): GT hot hit / base-rule FP hit / R1 FP hit')
for a_ in (0.2, 0.3, 0.5):
    for b_ in (0.3, 0.5, 0.7):
        m = ok & (tr.mo_fix_frac < a_) & (tr.mo_slip_med > b_)
        print(f'   a={a_} b={b_}: hot {int((m&tr.hot).sum())} (of {int((tr.hot&ok).sum())})  baseFP {int((m&~tr.hot&tr.base).sum())} (of {int((~tr.hot&tr.base&ok).sum())})  R1FP {int((m&~tr.hot&r1).sum())} (of {int((~tr.hot&r1&ok).sum())})')
# which hot boxes fail (to understand)
bad = tr[ok & tr.hot & (tr.mo_fix_frac < 0.3) & (tr.mo_slip_med > 0.5)]
print('  GT hot flagged as glare:', bad.groupby('group').size().to_dict(), ' tracks', bad.track.nunique())
print(bad[['key', 'obj', 'track', 'mo_pairs_mv', 'mo_slip_med', 'mo_fix_frac', 'peak_z', 'dself', 'A06_a', 'short_px']].head(12).to_string())

te = load('test')
B = json.load(open('/tmp/batches.json')); bat = {}
for name in ('rule_gray_159', 'model_gray_87', 'tmhot_121'):
    for k, idxs in B[name].items():
        for i in idxs: bat[(k, i)] = {'rule_gray_159': 'rule', 'model_gray_87': 'model', 'tmhot_121': 'tm'}[name]
te['batch'] = [bat.get((k, o), '') for k, o in zip(te.key, te.obj)]
te['hot'] = te.label == 'hotspot'
ft = te[te.track.isin(te[te.hot].track.unique())]
agg = ft.groupby('track').agg(scene=('scene', 'first'), frames=('key', 'size'), hot=('hot', 'sum'), rule=('batch', lambda s: int((s == 'rule').sum())),
                              model=('batch', lambda s: int((s == 'model').sum())), tm=('batch', lambda s: int((s == 'tm').sum())),
                              n_mod=('n_mod', 'median'), short=('short_px', 'median'), pz=('peak_z', 'median'), dself=('dself', 'median'),
                              uz=('uniform_z', 'median'), a06=('A06_a', 'median'), w06=('A06_w', 'median'), h06=('A06_h', 'median'),
                              ratio=('A03_a', 'median'), base=('base', 'mean'), refl=('Acr_reflect', 'mean'), cross=('Acr_crossbar', 'mean'), halo=('Acr_halo', 'mean'),
                              slip=('mo_slip_med', 'median'), fix=('mo_fix_frac', 'median'), mvp=('mo_pairs_mv', 'median'))
agg['ratio'] = agg.ratio / agg.a06
print('\n== TEST flagged tracks (sorted by #hot boxes)')
print(agg.sort_values('hot', ascending=False).round(2).to_string())
agg.to_csv(D + 'test_flagged_tracks_features.csv')
tr.to_parquet(D + 'all_train.parquet', index=False); te.to_parquet(D + 'all_test.parquet', index=False)
