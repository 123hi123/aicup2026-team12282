# -*- coding: utf-8 -*-
"""Unsupervised hotspot outlier scores on v20 module features (no labels)."""
import json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hotrank_train import add_feats, CACHE, BATCHES, rankdata

def gate(te, score, batches, prec):
    idx = {(k, int(o)): i for i, (k, o) in enumerate(zip(te['key'], te['obj']))}
    pct = rankdata(score) / len(score)
    rows = {}
    for n, ks in batches.items():
        v = [pct[idx[(k,int(o))]] for k, os_ in ks.items() for o in os_ if (k,int(o)) in idx]
        rows[n] = float(np.mean(v)) if v else float('nan')
    names = [n for n in prec if n in rows]
    a = rankdata([rows[n] for n in names]); b = rankdata([prec[n] for n in names])
    rho = float(np.corrcoef(a, b)[0,1])
    return rows, rho, names

def main():
    te = pd.read_parquet(CACHE + 'feats_test_official.parquet')
    te = add_feats(te)
    feats = ['peak_pct','peak_z','wpeak_pct','wpeak_z','wpeak_k_pct','wpeak_k_z',
             'peak_kmean','peak_kmed','wpeak_kmean','wpeak_kmed','n_px_pct','n_px_z',
             'd_center','n_mod','peak_plus','peak_min','peak_wk','wpeak_wk',
             'peak_over_wpeak','d_center']
    feats = [f for f in dict.fromkeys(feats) if f in te.columns]
    X = np.nan_to_num(te[feats].to_numpy(float), nan=0, posinf=0, neginf=0)
    panel = (te['label'] == 'solar_panel').to_numpy()
    batches = json.load(open(BATCHES))
    prec = {'full_color_992':0.584,'tdemote_120':0.465,'tmhot_121':0.428,
            'v20b_131':0.17,'v20_extra_187':0.084}
    res = {}
    models = {
      'iso200': IsolationForest(n_estimators=300, max_samples='auto', contamination='auto', random_state=0),
      'iso_em': IsolationForest(n_estimators=300, max_samples=min(4096,panel.sum()), contamination=0.08, random_state=0),
    }
    for name, m in models.items():
        m.fit(X[panel])
        s = -m.score_samples(X)
        rows, rho, names = gate(te, s, batches, prec)
        res[name] = {'rho':rho, 'rows':{n:round(rows[n],3) for n in names}}
        print(name, 'rho=%.3f'%rho, {n:round(rows[n],3) for n in names})
    # LOF on panels (novelty=False on all)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=0.08)
    lof.fit(X[panel])
    s = -lof.score_samples(X)
    rows, rho, names = gate(te, s, batches, prec)
    res['lof'] = {'rho':rho,'rows':{n:round(rows[n],3) for n in names}}
    print('lof', 'rho=%.3f'%rho, {n:round(rows[n],3) for n in names})
    json.dump(res, open('/home/joe/aicup/plan_v2/diagnostics/hotrank/unsup.json','w'), indent=1)
    # save iso scores for optional build
    te[['key','obj','label']].assign(iso=-models['iso200'].score_samples(X)).to_parquet('/home/joe/aicup/plan_v2/diagnostics/hotrank/unsup_scores.parquet')

if __name__ == '__main__':
    main()
