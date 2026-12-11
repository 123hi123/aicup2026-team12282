# -*- coding: utf-8 -*-
"""PVF-10 transfer, step 4: build candidate submissions from the base file and the model scores (CPU, local).

policies (only labels change; boxes, EO and gray IR are untouched unless --gray-add):
  swap   colour hotspots: demote the k lowest-ranked current hotspots, promote the k highest-ranked colour panels
         (count stays the same); ranking = fused percentile (model p_hot and the v20 formula, equal weight)
  fused  colour hotspots = the top N colour boxes by the fused percentile, N = the base's colour hotspot count
  model  same as fused but ranking = model p_hot only
--gray-add T  additionally turn gray panels with p_hot >= T into hotspots (additions only: text-score safe)
New hotspots take the image's most common hotspot sentence, else the base's most common colour/gray sentence.
A demotion that would remove the last box of some sentence is skipped (text-score guard).
"""
import argparse
import collections
import json

import numpy as np


def pct(x):
    return np.argsort(np.argsort(x, kind='stable'), kind='stable') / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--scores', required=True, help='pvf_infer output')
    ap.add_argument('--v20', required=True, help='{key|obj: v20 score} for every pseudo-colour box')
    ap.add_argument('--domain', required=True, help='{key: colour|gray}')
    ap.add_argument('--policy', choices=['none', 'swap', 'fused', 'model'], default='none')
    ap.add_argument('--k', type=int, default=100)
    ap.add_argument('--gray-add', type=float, default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sub = json.load(open(a.base, encoding='utf-8'))
    S = json.load(open(a.scores))
    V = json.load(open(a.v20))
    dom = json.load(open(a.domain))
    out = json.loads(json.dumps(sub))

    def common(lab_domain):
        c = collections.Counter(o.get('reason') for k, v in sub.items() if dom.get(k) == lab_domain
                                for o in v if o['label'] == 'hotspot' and o.get('reason'))
        return c.most_common(1)[0][0]
    fallback = {'color': common('color'), 'gray': common('gray')}
    reason_cnt = collections.Counter(o.get('reason') for v in out.values() for o in v if o.get('reason'))

    def promote(k, j):
        c = collections.Counter(x.get('reason') for x in out[k] if x['label'] == 'hotspot' and x.get('reason'))
        r = c.most_common(1)[0][0] if c else fallback[dom[k]]
        out[k][j] = {'label': 'hotspot', 'points': out[k][j]['points'], 'reason': r}
        reason_cnt[r] += 1

    def demote(k, j):
        r = out[k][j].get('reason')
        if r and reason_cnt[r] <= 1:
            return False
        if r:
            reason_cnt[r] -= 1
        out[k][j] = {'label': 'solar_panel', 'points': out[k][j]['points']}
        return True

    log = collections.Counter()
    if a.policy != 'none':
        keys = sorted((k, j) for k, v in sub.items() if dom.get(k) == 'color' for j in range(len(v)))
        ph = np.array([S[k][str(j)][0] for k, j in keys])
        v2 = np.array([V[f'{k}|{j}'] for k, j in keys])
        rank = pct(ph) if a.policy == 'model' else pct((pct(ph) + pct(v2)) / 2)
        cur = np.array([sub[k][j]['label'] == 'hotspot' for k, j in keys])
        if a.policy == 'swap':
            hot_i = np.nonzero(cur)[0][np.argsort(rank[cur])]
            pan_i = np.nonzero(~cur)[0][np.argsort(-rank[~cur])]
            nd = 0
            for i in hot_i:
                if nd >= a.k:
                    break
                if demote(*keys[i]):
                    nd += 1
            for i in pan_i[:nd]:
                promote(*keys[i])
            log['colour demoted'] += nd
            log['colour promoted'] += nd
        else:
            n = int(cur.sum())
            want = set(np.argsort(-rank)[:n].tolist())
            for i, (k, j) in enumerate(keys):
                if cur[i] and i not in want:
                    log['colour demoted'] += demote(k, j)
            for i, (k, j) in enumerate(keys):
                if not cur[i] and i in want:
                    promote(k, j); log['colour promoted'] += 1
    if a.gray_add is not None:
        for k, v in sub.items():
            if dom.get(k) != 'gray':
                continue
            for j, o in enumerate(v):
                if o['label'] == 'solar_panel' and S[k][str(j)][0] >= a.gray_add:
                    promote(k, j); log['gray added'] += 1
    assert sum(len(v) for v in sub.values()) == sum(len(v) for v in out.values())
    before = {o.get('reason') for v in sub.values() for o in v if o.get('reason')}
    after = {o.get('reason') for v in out.values() for o in v if o.get('reason')}
    assert before <= after, 'a reason sentence disappeared'
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    cnt = collections.Counter(o['label'] for v in out.values() for o in v)
    print(dict(log), '| output', dict(cnt), '->', a.out)


if __name__ == '__main__':
    main()
