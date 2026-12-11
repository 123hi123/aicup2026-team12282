# -*- coding: utf-8 -*-
"""fusion lens / step 00: print schemas + coverage of every signal file (read-only)."""
import json
import os
import sys

import numpy as np
import pandas as pd

A = os.path.expanduser('~/aicup')
V2 = A + '/plan_v2'
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 80)
pd.set_option('display.max_colwidth', 60)


def show(path, n=3):
    print('=' * 110)
    print(path)
    df = pd.read_parquet(path)
    print('shape', df.shape)
    print('columns:', list(df.columns))
    print(df.head(n).T.to_string()[:6000])
    return df


for rel in ['cache/v20/feats_test_official.parquet', 'cache/v20/feats_train_sim.parquet',
            'test_preds/candidates.parquet', 'test_preds/crop_cls_probs.parquet',
            'test_preds/stage5_pred_meta_cliff_safe.parquet', 'test_preds/stage4_features.parquet',
            'diagnostics/hotrank/test_scores.parquet', 'diagnostics/hotrank/unsup_scores.parquet']:
    try:
        df = show(V2 + '/' + rel)
        for c in ('domain', 'label', 'view', 'modality', 'split', 'src'):
            if c in df.columns:
                print('value_counts', c, df[c].value_counts(dropna=False).to_dict())
    except Exception as e:  # noqa: BLE001
        print('ERR', rel, repr(e))

for rel in ['cache/v20/select_stats.json', 'cache/pvf/test_meta.json', 'cache/pvf/pvf_meta.json',
            'diagnostics/hotrank/report.json', 'diagnostics/hotrank/unsup.json']:
    print('=' * 110)
    print(rel)
    try:
        d = json.load(open(V2 + '/' + rel))
        s = json.dumps(d, ensure_ascii=False)
        print(s[:3000])
    except Exception as e:  # noqa: BLE001
        print('ERR', rel, repr(e))

for rel in ['cache/pvf/test_scores_mt_s7.json', 'cache/pvf/test_scores_pvfonly.json']:
    print('=' * 110)
    print(rel)
    d = json.load(open(V2 + '/' + rel))
    print(type(d).__name__, len(d))
    if isinstance(d, dict):
        ks = list(d.keys())
        print('keys', ks[:10])
        for k in ks[:6]:
            v = d[k]
            if isinstance(v, (list, dict)):
                print(k, type(v).__name__, len(v), json.dumps(v, ensure_ascii=False)[:400])
            else:
                print(k, v)
    else:
        print(json.dumps(d[:3], ensure_ascii=False)[:800])

d = json.load(open(V2 + '/cache/v20/adjacency_test_pseudo.json'))
print('=' * 110)
print('adjacency keys', list(d.keys()))
for s in d:
    a = d[s]
    print(s, {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in a.items()})
p = json.load(open(V2 + '/cache/v20/palette_v20.json'))
print('palette keys', {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in p.items()})
