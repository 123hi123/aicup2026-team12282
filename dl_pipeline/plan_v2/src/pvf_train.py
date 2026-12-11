# -*- coding: utf-8 -*-
"""PVF-10 transfer, step 2: hotspot classifier on module crops (runs on biglaptop, GPU).

modes
  pvf_only   10-class PVF-10 classifier; zero-shot hotspot score on our train modules (they are all unseen plants)
  multitask  shared backbone: PVF-10 10-class head + our binary hotspot head, trained jointly
  comp_only  our binary hotspot head only (ImageNet init) = the control for what PVF-10 adds
--holdout G0x keeps that train group out (leave-one-group-out); 'none' trains on everything (final model).

Our train modules are gray; they are coloured on the fly with the test palette over a randomised range
(lo' = lo - u*r, hi' = hi + v*r, r = P99 - P1 of the image), so that their colours span the real test spread
(measured: real test module median palette index p10/p50/p90 = 34/132/204; P1-P99 alone gives 112/160/222).
Evaluation colours every held-out module twice: 'doc' (u=v=0, the doc-8.4 setting) and 'mid' (u=0, v=0.3).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

O = '/home/joe/aicup/plan_v2/cache/pvf/'
CK = '/home/joe/aicup/plan_v2/checkpoints/pvf/'
PAL = json.load(open('/home/joe/aicup/plan_v2/cache/v20/palette_v20.json'))['pal']
PAL_RGB = np.asarray(PAL, float).round().clip(0, 255).astype(np.uint8)[:, ::-1].copy()
CLASSES = json.load(open(O + 'pvf_meta.json'))['classes']
HOTLIKE = ['break', 'Debris cover', 'junction box heat', 'hot cell', 'short circuit panel', 'string short circuit',
           'substring open circuit']
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
EVAL_SETS = {'doc': (0.0, 0.0), 'mid': (0.0, 0.3)}


def colorize(g, lo, hi, u, v):
    r = max(float(hi - lo), 1.0)
    a = lo - u * r
    idx = np.clip((g.astype(np.float32) - a) / (r * (1.0 + u + v)) * 255.0, 0, 255).astype(np.uint8)
    rgb = PAL_RGB[idx]
    rgb[g <= 14] = 0
    return rgb


def augment(x, rng, jpeg=True):
    k = int(rng.integers(4))
    x = np.rot90(x, k)
    if rng.random() < 0.5:
        x = x[:, ::-1]
    if rng.random() < 0.5:
        x = x[::-1]
    x = np.ascontiguousarray(x)
    if jpeg and rng.random() < 0.5:
        x = cv2.imdecode(cv2.imencode('.jpg', x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])[1],
                         cv2.IMREAD_COLOR)[:, :, ::-1]
    return x


def to_tensor(batch):
    x = (np.stack(batch).astype(np.float32) - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


class Net(nn.Module):
    def __init__(self, init):
        super().__init__()
        self.backbone = timm.create_model('convnext_small.fb_in1k', pretrained=(init == 'imagenet'), num_classes=0)
        d = self.backbone.num_features
        self.pvf = nn.Linear(d, len(CLASSES))
        self.hot = nn.Linear(d, 1)

    def forward(self, x):
        f = self.backbone(x)
        return self.pvf(f), self.hot(f).squeeze(1)


def auc_ap(score, y):
    o = np.argsort(-score, kind='stable')
    ys = y[o]
    tp = np.cumsum(ys)
    P = ys.sum()
    N = len(ys) - P
    if P == 0 or N == 0:
        return float('nan'), float('nan')
    ap = float((tp[ys == 1] / (np.nonzero(ys == 1)[0] + 1)).mean())
    from scipy.stats import rankdata
    r = rankdata(score)
    auc = float((r[y == 1].sum() - P * (P + 1) / 2) / (P * N))
    return auc, ap


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out_p, out_h = [], []
    for s in range(0, len(X), bs):
        xb = to_tensor(list(X[s:s + bs])).cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lp, lh = model(xb)
        # TTA: horizontal flip
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lp2, lh2 = model(torch.flip(xb, dims=[3]))
        out_p.append(((F.softmax(lp.float(), 1) + F.softmax(lp2.float(), 1)) / 2).cpu().numpy())
        out_h.append(((torch.sigmoid(lh.float()) + torch.sigmoid(lh2.float())) / 2).cpu().numpy())
    return np.concatenate(out_p), np.concatenate(out_h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['pvf_only', 'multitask', 'comp_only'])
    ap.add_argument('--holdout', default='none')
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--bs', type=int, default=64, help='per source')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(CK, exist_ok=True)
    name = f'{a.mode}_{a.holdout}_s{a.seed}{a.tag}'
    t0 = time.time()

    pvf = dict(np.load(O + 'pvf.npz'))
    pv_tr = np.nonzero(pvf['split'] == 'train')[0]
    pv_te = np.nonzero(pvf['split'] == 'test')[0]
    tg = dict(np.load(O + 'train_gray.npz'))
    ok = tg['ok'].astype(bool)
    grp, hot = tg['a'], tg['b'].astype(int)
    tr_mask = ok & (grp != a.holdout)
    pos = np.nonzero(tr_mask & (hot == 1))[0]
    neg = np.nonzero(tr_mask & (hot == 0))[0]

    model = Net('imagenet').cuda()
    use_pvf = a.mode in ('pvf_only', 'multitask')
    use_comp = a.mode in ('multitask', 'comp_only')
    bb = [p for n, p in model.named_parameters() if n.startswith('backbone')]
    hd = [p for n, p in model.named_parameters() if not n.startswith('backbone')]
    opt = torch.optim.AdamW([{'params': bb, 'lr': 1e-4}, {'params': hd, 'lr': 1e-3}], weight_decay=0.05)
    warm = int(0.05 * a.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, a.steps) / a.steps)))
    # class-balanced PVF sampling
    cls_w = 1.0 / np.bincount(pvf['y'][pv_tr], minlength=len(CLASSES))
    pv_p = cls_w[pvf['y'][pv_tr]]
    pv_p /= pv_p.sum()

    model.train()
    for step in range(a.steps):
        loss = 0.0
        if use_pvf:
            ii = rng.choice(pv_tr, a.bs, p=pv_p)
            xb = to_tensor([augment(pvf['x'][i], rng, jpeg=False) for i in ii]).cuda(non_blocking=True)
            yb = torch.from_numpy(pvf['y'][ii]).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lp, _ = model(xb)
            loss = loss + F.cross_entropy(lp.float(), yb, label_smoothing=0.1)
        if use_comp:
            ip = rng.choice(pos, a.bs // 2)
            ineg = rng.choice(neg, a.bs - a.bs // 2)
            ii = np.concatenate([ip, ineg])
            batch = []
            for i in ii:
                u = rng.uniform(-0.05, 0.3)
                v = rng.uniform(0.0, 1.6) if rng.random() < 0.8 else rng.uniform(0.0, 0.3)
                batch.append(augment(colorize(tg['x'][i], tg['lo'][i], tg['hi'][i], u, v), rng))
            xb = to_tensor(batch).cuda(non_blocking=True)
            yb = torch.from_numpy(hot[ii].astype(np.float32)).cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                _, lh = model(xb)
            loss = loss + F.binary_cross_entropy_with_logits(lh.float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f'[{name}] step {step} loss {float(loss):.4f} {time.time() - t0:.0f}s', flush=True)

    res = {'name': name, 'mode': a.mode, 'holdout': a.holdout, 'steps': a.steps, 'seed': a.seed}
    if use_pvf:
        pp, _ = predict(model, pvf['x'][pv_te])
        res['pvf_test_acc'] = float((pp.argmax(1) == pvf['y'][pv_te]).mean())
    # evaluation on train modules: held-out group (or every group for pvf_only zero-shot)
    groups = ['G01', 'G02', 'G03', 'G04'] if a.mode == 'pvf_only' else [a.holdout]
    hl = [CLASSES.index(c) for c in HOTLIKE]
    res['eval'] = {}
    for g in groups:
        if g == 'none':
            continue
        # every module of the group's images (hotspots + panels)
        sel = np.nonzero(ok & (grp == g))[0]
        y = hot[sel]
        for es, (u, v) in EVAL_SETS.items():
            X = np.stack([colorize(tg['x'][i], tg['lo'][i], tg['hi'][i], u, v) for i in sel])
            pp, ph = predict(model, X)
            r = {}
            if use_comp:
                r['hot_head'] = auc_ap(ph, y)
            if use_pvf:
                r['pvf_hotlike'] = auc_ap(pp[:, hl].sum(1), y)
                r['pvf_not_healthy'] = auc_ap(1 - pp[:, CLASSES.index('healthy panel')], y)
                for c in ('hot cell', 'substring open circuit', 'break', 'junction box heat'):
                    r['pvf_' + c] = auc_ap(pp[:, CLASSES.index(c)], y)
            res['eval'][f'{g}|{es}'] = {k: [round(x, 4) for x in vv] for k, vv in r.items()}
            res['eval'][f'{g}|{es}']['n_pos'] = int(y.sum())
            res['eval'][f'{g}|{es}']['n'] = int(len(y))
    torch.save(model.state_dict(), CK + name + '.pt')
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(CK + name + '.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
