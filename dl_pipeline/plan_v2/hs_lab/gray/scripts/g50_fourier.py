# -*- coding: utf-8 -*-
"""Fourier band-stop residual score (teammate prompt 2026-11-30) on the rectified 60x100 gray crops of g10_feats.

Literal score `fz`:
  c = crop[3:-3, 5:-5];  c = clip((c - median(c)) / 32, -3, 3)
  FFT2 -> zero DC and radius <= 3 -> zero the strongest remaining row and column (and their mirrors)
  -> inverse -> P99.5 of the positive residual.
Extra columns are diagnostics for the train -> test shift (the literal score is gain dependent because of the /32):
  f_sig  robust sigma (1.4826 MAD) of the residual          f_snr  fz / f_sig (gain invariant while nothing clips)
  f_rms  rms of the residual                                 f_hf   share of non-DC spectral energy that survives the mask
  f_max  max of the residual                                 f_a / f_b  removed row / column index (folded)
  f_n    number of residual pixels above 0.5 * f_max (compactness of the surviving bright spot)
Outputs <data>/fourier_<split>.parquet, same row order as feats_<split>.parquet. CPU only.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd

D = os.path.expanduser('~/aicup/plan_v2/hs_lab/gray/data/')


def fourier_scores(crops, r_low=3.0, scale=32.0, clip=3.0, pct=99.5, chunk=4096):
    """crops: N x 60 x 100 uint8. Returns dict of float arrays (N,)."""
    n = len(crops)
    h, w = crops.shape[1] - 6, crops.shape[2] - 10
    r = np.hypot(np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None, :] * w)
    base = (r > r_low).astype(np.float64)
    out = {k: np.zeros(n) for k in ('fz', 'f_sig', 'f_snr', 'f_rms', 'f_hf', 'f_max', 'f_a', 'f_b', 'f_n')}
    for s in range(0, n, chunk):
        c = crops[s:s + chunk, 3:-3, 5:-5].astype(np.float64)
        c = np.clip((c - np.median(c, axis=(1, 2), keepdims=True)) / scale, -clip, clip)
        F = np.fft.fft2(c)
        A = np.abs(F)
        mm = A * base
        a = np.argmax(mm.max(2), axis=1)             # strongest row (vertical frequency index)
        b = np.argmax(mm.max(1), axis=1)             # strongest column
        m = np.broadcast_to(base, mm.shape).copy()
        i = np.arange(len(c))
        m[i, a, :] = 0; m[i, (-a) % h, :] = 0
        m[i, :, b] = 0; m[i, :, (-b) % w] = 0
        res = np.fft.ifft2(F * m).real
        pos = np.clip(res, 0, None).reshape(len(c), -1)
        fz = np.percentile(pos, pct, axis=1)
        rr = res.reshape(len(c), -1)
        med = np.median(rr, axis=1, keepdims=True)
        sig = 1.4826 * np.median(np.abs(rr - med), axis=1)
        e_all = (A ** 2).reshape(len(c), -1).sum(1) - A[:, 0, 0] ** 2
        e_keep = ((A * m) ** 2).reshape(len(c), -1).sum(1)
        mx = rr.max(1)
        sl = slice(s, s + len(c))
        out['fz'][sl] = fz
        out['f_sig'][sl] = sig
        out['f_snr'][sl] = fz / np.maximum(sig, 1e-6)
        out['f_rms'][sl] = np.sqrt((rr ** 2).mean(1))
        out['f_hf'][sl] = e_keep / np.maximum(e_all, 1e-12)
        out['f_max'][sl] = mx
        out['f_a'][sl] = np.minimum(a, h - a)
        out['f_b'][sl] = np.minimum(b, w - b)
        out['f_n'][sl] = (rr >= 0.5 * mx[:, None]).sum(1)
    return out


def _literal_one(c):
    """The prompt's snippet verbatim (for the self-check)."""
    c = c[3:-3, 5:-5].astype(np.float64)
    c = np.clip((c - np.median(c)) / 32, -3, 3)
    h, w = c.shape; r = np.hypot(np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None, :] * w)
    F = np.fft.fft2(c); m = np.ones((h, w)); m[r <= 3] = 0; mm = np.abs(F) * m
    a = np.argmax(mm.max(1)); b = np.argmax(mm.max(0))
    m[a, :] = m[-a % h, :] = 0; m[:, b] = m[:, -b % w] = 0
    return np.percentile(np.clip(np.fft.ifft2(F * m).real, 0, None), 99.5)


def main():
    for split in ('train', 'test'):
        t0 = time.time()
        crops = np.load(D + f'crops_{split}.npy')
        f = pd.read_parquet(D + f'feats_{split}.parquet', columns=['key', 'obj'])
        assert len(f) == len(crops)
        o = fourier_scores(crops)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(crops), 300, replace=False)
        ref = np.array([_literal_one(crops[i]) for i in idx])
        err = float(np.abs(ref - o['fz'][idx]).max())
        assert err < 1e-9, err
        df = pd.DataFrame(o); df.insert(0, 'obj', f.obj.values); df.insert(0, 'key', f.key.values)
        df.to_parquet(D + f'fourier_{split}.parquet', index=False)
        print(split, df.shape, 'self-check max err', err, 'fz q[5,25,50,75,95,99]',
              np.round(np.percentile(o['fz'], [5, 25, 50, 75, 95, 99]), 3), round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
