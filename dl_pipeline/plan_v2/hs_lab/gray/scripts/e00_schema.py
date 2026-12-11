# Exploration: schemas of the remote tables relevant to gray-IR hotspots. Read-only.
import os, json, glob
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pandas as pd, numpy as np
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80); pd.set_option('display.max_colwidth', 60)
B = os.path.expanduser('~/aicup/plan_v2/')
B1 = os.path.expanduser('~/aicup/plan_v1/')
def show(p, n=3):
    try:
        d = pd.read_parquet(p)
    except Exception as e:
        print('ERR', p, e); return None
    print('\n###', p.replace(os.path.expanduser('~'), '~'), d.shape)
    print(list(d.columns))
    with pd.option_context('display.max_rows', 10):
        print(d.head(n).T.to_string()[:3000])
    return d
m = show(B + 'test_preds/stage5_pred_meta_cliff_safe.parquet')
if m is not None:
    print(m.domain.value_counts().to_dict())
    g = m[m.domain == 'IR_gray']
    print('IR_gray objs', len(g), 'labels', g.label.value_counts().to_dict(), 'images', g.key.nunique())
    h = g[g.label == 'hotspot']
    for c in ['kind', 'rescued', 'guard', 'guard_reason', 'reason_src', 'base_src', 'gate_fire', 'src']:
        if c in h.columns:
            print(' ', c, h[c].astype(str).value_counts().head(10).to_dict())
c = show(B + 'test_preds/candidates.parquet')
p = show(B + 'test_preds/crop_cls_probs.parquet')
for f in ['stage4_features.parquet', 'stage4_clf_probs.parquet', 'reason_mbr.parquet']:
    show(B + 'test_preds/' + f, 2)
print('\n== plan_v1 test_preds'); print(os.listdir(B1 + 'test_preds'))
show(B1 + 'test_preds/stage5_pred_meta_primary.parquet', 2)
print('\n== plan_v1 cache'); 
show(B1 + 'cache/stage1_image_stats.parquet', 2)
print(open(B1 + 'cache/ir_palette_info.json').read()[:600])
print('\n== v20 cache')
show(B + 'cache/v20/feats_train_sim.parquet', 2)
print(open(B + 'cache/v20/select_stats.json').read()[:1500])
print('\n== splits', os.listdir(B + 'splits'), os.listdir(B1 + 'splits') if os.path.isdir(B1 + 'splits') else None)
print('\n== oof'); show(B + 'oof/stage5_pred_meta_cliff_safe.parquet', 2)
print(open(os.path.expanduser('~/aicup/shared_data/supplement/train_groups.csv')).read()[:400])
