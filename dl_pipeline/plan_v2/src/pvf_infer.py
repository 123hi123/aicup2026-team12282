# -*- coding: utf-8 -*-
"""PVF-10 transfer, step 3: score every test IR box (runs on biglaptop, GPU).

Ensemble = every multitask checkpoint given on the command line (hot head, sigmoid, + h-flip TTA).
  pseudo-colour test boxes : the real RGB crops (test.npz)
  gray test boxes          : gray crops coloured with the test palette at v in {0.0, 0.3, 0.8} (u = 0), averaged
Writes cache/pvf/test_scores.json: {key: {obj: [p_hot, p_pvf_hotlike, top_pvf_class, p_pvf_healthy, [10 PVF class probs]]}}.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pvf_train as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--out', default=T.O + 'test_scores.json')
    a = ap.parse_args()
    tc = dict(np.load(T.O + 'test.npz'))
    tg = dict(np.load(T.O + 'test_gray.npz'))
    col = np.nonzero(tc['pseudo'])[0]
    hl = [T.CLASSES.index(c) for c in T.HOTLIKE]
    views = {'colour': [tc['x'][col]]}
    views['gray'] = [np.stack([T.colorize(g, lo, hi, 0.0, v) for g, lo, hi in zip(tg['x'], tg['lo'], tg['hi'])])
                     for v in (0.0, 0.3, 0.8)]
    acc = {k: [] for k in views}
    for ck in a.ckpt:
        m = T.Net('none').cuda()
        m.load_state_dict(torch.load(ck, map_location='cuda'))
        for k, Xs in views.items():
            ph_all, pp_all = [], []
            for X in Xs:
                pp, ph = T.predict(m, X)
                ph_all.append(ph); pp_all.append(pp)
            acc[k].append((np.mean(ph_all, 0), np.mean(pp_all, 0)))
        del m
        torch.cuda.empty_cache()
    out = {}
    for k, keys, objs in (('colour', tc['key'][col], tc['obj'][col]), ('gray', tg['key'], tg['idx'])):
        ph = np.mean([x[0] for x in acc[k]], 0)
        pp = np.mean([x[1] for x in acc[k]], 0)
        for key, j, h, p in zip(keys, objs, ph, pp):
            out.setdefault(str(key), {})[int(j)] = [round(float(h), 5), round(float(p[hl].sum()), 5),
                                                     T.CLASSES[int(p.argmax())],
                                                     round(float(p[T.CLASSES.index('healthy panel')]), 5),
                                                     [round(float(x), 4) for x in p]]
    json.dump(out, open(a.out, 'w'))
    n = sum(len(v) for v in out.values())
    print('scored', n, 'boxes in', len(out), 'images ->', a.out)


if __name__ == '__main__':
    main()
