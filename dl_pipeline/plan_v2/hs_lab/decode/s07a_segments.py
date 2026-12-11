# -*- coding: utf-8 -*-
"""s07a: burst segments of the 696 test IR images from 48x36 thumbnail correlation (CPU, seconds).

Only used to model how a public image list could be clustered (Monte-Carlo in s07b) and for design effects.
Output: segments.json {key: segment id}, stats printed.
"""
import json
import os

import cv2
import numpy as np

import dlib as D

cv2.setNumThreads(3)
CK = D.color_keys()
ref = D.load(D.REF)
keys = D.ir_keys(ref)
root = f"{D.HOME}/aicup/shared_data"
T = []
for k in keys:
    g = cv2.imread(os.path.join(root, k), cv2.IMREAD_GRAYSCALE)
    t = cv2.resize(g, (48, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    t /= (np.linalg.norm(t) + 1e-9)
    T.append(t)
T = np.stack(T)
Cm = T @ T.T
np.fill_diagonal(Cm, 0)
iscol = np.array([k in CK for k in keys])


def components(thr):
    n = len(keys)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ii, jj = np.nonzero(np.triu(Cm >= thr, 1))
    for i, j in zip(ii, jj):
        if iscol[i] != iscol[j]:
            continue
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    lab = np.array([find(i) for i in range(n)])
    return lab


for thr in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94):
    lab = components(thr)
    print(f"thr {thr}: segments gray {len(set(lab[~iscol]))} colour {len(set(lab[iscol]))} "
          f"largest {np.bincount(np.unique(lab, return_inverse=True)[1]).max()}")
for thr, fn in ((0.85, "segments.json"), (0.90, "segments_090.json")):
    lab = components(thr)
    _, inv = np.unique(lab, return_inverse=True)
    json.dump({k: int(s) for k, s in zip(keys, inv)}, open(f"{D.WS}/{fn}", "w"))
    print("saved", fn, "with", len(set(inv)), f"segments (thr {thr})")
