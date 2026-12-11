# -*- coding: utf-8 -*-
"""Steps C_logo_Gxx / C_cf_fK (GPU) of CNR, the gated challenger of the v20 formula (configs/v20.yaml `cnr:`).

    AICUP_CNR_TRAIN_APPROVED=1 flock /tmp/aicup_gpu.lock env AICUP_GPU_LOCK_HELD=1 \
        python -B src/s6cnr_train.py --run logo_G01          # leave-one-group-out evaluation run
        python -B src/s6cnr_train.py --run cf_f0             # cross-fit run on the test domain
    python -B src/s6cnr_train.py --run cf_f0 --plan-only     # CPU: pool / plan sizes + hygiene, no torch, no GPU

TRAINING NEEDS THE USER'S EXPLICIT APPROVAL: without AICUP_CNR_TRAIN_APPROVED=1 the script exits with code 2 before it
imports torch (run_v20.sh never retries exit code 2).

logo_G: simulated modules of every OTHER group (training copies 1..n) + the test pseudo-labels (label-free); after the
        last epoch the held-out group's deterministic eval copy (copy 0 = the doc-8.4 simulator) is scored.
cf_fK:  simulated modules of ALL groups + the pseudo-labels of the OTHER folds (folds = connected components of the
        adjacency graph: no fold-K image or adjacent frame contributes a pseudo-label); fold K's test modules are
        scored.
Model s6cnr_model.CNR (timm convnext_small.fb_in1k, offline pretrained weights, tabular branch with modality dropout),
AdamW + warmup-cosine, bf16 autocast, balanced epochs (s6cnr_data.epoch_plan), random flips, a FIXED number of epochs,
the LAST epoch is kept (no selection on any validation data). Scores = mean logit over cnr.train.tta views, with the
tabular input (cnr) and nulled (cnr_vis = visual-only ablation).
Outputs: checkpoints/cnr/<run>/{model.pt, DONE.json}, cache/cnr/preds/<run>.parquet.
"""
from __future__ import annotations

import v2common as V  # noqa: E402  (must precede every v1 import, rule R2)

import argparse
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import s6v20_core as K
import s6cnr_data as D

C = V.C
APPROVAL_ENV = "AICUP_CNR_TRAIN_APPROVED"
CKPT_DIR = V.CKPT / "cnr"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [s6cnr_train] {msg}", flush=True)


def require_approval() -> None:
    """Exit code 2 unless the user explicitly approved CNR training (AICUP_CNR_TRAIN_APPROVED=1)."""
    if os.environ.get(APPROVAL_ENV) != "1":
        print(f"[s6cnr_train] REFUSED: CNR training needs the user's explicit approval. Re-launch with "
              f"{APPROVAL_ENV}=1, e.g. `{APPROVAL_ENV}=1 bash src/run_v20.sh --from C_logo_G01 --to C_eval`.",
              file=sys.stderr, flush=True)
        raise SystemExit(2)


def run_dir(run_id: str) -> Path:
    return CKPT_DIR / run_id


def pred_path(run_id: str) -> Path:
    return D.PRED_DIR / f"{run_id}.parquet"


# ----------------------------------------------------------------------------- batches
def load_batch(store, plan: dict, sl: slice) -> dict:
    x, tab = store.gather(plan["src"][sl], plan["row"][sl], plan["copy"][sl])
    return {"x": x, "tab": tab, "y": plan["y"][sl], "fh": plan["fh"][sl], "fv": plan["fv"][sl],
            "keep": plan["keep"][sl]}


def iter_batches(store, plan: dict, bs: int, prefetch: int = 3):
    """Full batches of an epoch plan (drop_last), assembled ahead of time by a small thread pool."""
    nb = len(plan["row"]) // bs
    with ThreadPoolExecutor(max_workers=max(1, prefetch)) as ex:
        futs = collections.deque(ex.submit(load_batch, store, plan, slice(i * bs, (i + 1) * bs))
                                 for i in range(min(prefetch, nb)))
        nxt = len(futs)
        while futs:
            b = futs.popleft().result()
            if nxt < nb:
                futs.append(ex.submit(load_batch, store, plan, slice(nxt * bs, (nxt + 1) * bs)))
                nxt += 1
            yield b


def train_step(model, opt, sched, b: dict, dev, amp: bool, clip: float) -> float:
    """One optimisation step on a batch dict (x uint8 (B,3,H,W), tab, y, fh, fv, keep). Returns the BCE loss."""
    import torch
    import s6cnr_model as M
    x = torch.from_numpy(np.ascontiguousarray(b["x"])).to(dev, non_blocking=True)
    x = M.apply_flips(x, torch.from_numpy(np.asarray(b["fh"], bool)).to(dev),
                      torch.from_numpy(np.asarray(b["fv"], bool)).to(dev))
    tab = torch.from_numpy(np.asarray(b["tab"], np.float32)).to(dev, non_blocking=True)
    present = torch.from_numpy(np.asarray(b["keep"], np.float32)).to(dev, non_blocking=True)
    y = torch.from_numpy(np.asarray(b["y"], np.float32)).to(dev, non_blocking=True)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bool(amp)):
        logit = model(x, tab, present)
    loss = M.bce(logit, y)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite training loss {float(loss)}")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    if sched is not None:
        sched.step()
    return float(loss.detach())


def predict(model, store, src: np.ndarray, rows: np.ndarray, copy: np.ndarray, cc: dict, dev, amp: bool) -> tuple:
    """(cnr, cnr_vis): mean logit over the cnr.train.tta views with the tabular input / with it nulled (one backbone
    pass per view)."""
    import torch
    import s6cnr_model as M
    views = list(cc["train"]["tta"])
    ib = int(cc["train"]["infer_batch"])
    n = len(rows)
    full, vis = np.zeros(n), np.zeros(n)
    model.eval()
    with torch.inference_mode():
        for a in range(0, n, ib):
            sl = slice(a, min(a + ib, n))
            x, tab = store.gather(src[sl], rows[sl], copy[sl])
            x = torch.from_numpy(x).to(dev)
            tab = torch.from_numpy(tab).to(dev)
            on = torch.ones(len(x), device=dev)
            lf = torch.zeros(len(x), device=dev)
            lv = torch.zeros(len(x), device=dev)
            for vn in views:
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bool(amp)):
                    f = model.features(M.view(x, vn))
                    lf += model.head(f, tab, on).float()
                    lv += model.head(f, None, None).float()
            full[sl] = (lf / len(views)).cpu().numpy()
            vis[sl] = (lv / len(views)).cpu().numpy()
    return full, vis


def save_ckpt(path: Path, model, meta: dict) -> None:
    import torch
    path = V.guard_write(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- one run
def plan_run(run_id: str) -> dict:
    """CPU: the run's pool (hygiene-checked) and epoch plans. No torch."""
    c = K.cfg()
    cc = D.ccfg(c)
    sim, test, folds = D.load_meta()
    pool = D.run_pool(run_id, sim, test, cc)
    hyg = D.check_hygiene(pool, sim, test, [tuple(p) for p in folds["pairs"]])
    salt = D.stable_salt("cnr", run_id)
    plans = [D.epoch_plan(pool, cc, ep, salt) for ep in range(int(cc["train"]["epochs"]))]
    return {"c": c, "cc": cc, "sim": sim, "test": test, "pool": pool, "hygiene": hyg, "salt": salt, "plans": plans}


def train_run(run_id: str) -> dict:
    import torch
    import s6cnr_model as M
    t0 = time.time()
    P = plan_run(run_id)
    cc, sim, test, pool, plans = P["cc"], P["sim"], P["test"], P["pool"], P["plans"]
    t = cc["train"]
    bs, epochs = int(t["batch"]), int(t["epochs"])
    spe = [len(p["row"]) // bs for p in plans]
    total = int(sum(spe))
    if total == 0 or not len(pool["sim_pos"]) + len(pool["pl_pos"]):
        raise RuntimeError(f"{run_id}: empty training pool {D.pool_sizes(pool)}")
    out = run_dir(run_id)
    V.guard_write(out).mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():                       # retraining: the old flag must not outlive the weights
        (out / "DONE.json").unlink()
    fp = D.data_fingerprint(cc)                            # the C_data products this run trains on (checked by C_eval)
    C.seed_everything(int(t["seed"]) + P["salt"] % 100000)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    model = M.build_model(cc).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(M.param_groups(model, float(t["lr"]), float(t["wd"]), float(t["head_lr_mult"])),
                            lr=float(t["lr"]), betas=(0.9, 0.999), fused=True)
    warm = max(1, int(round(float(t["warmup_frac"]) * total)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, M.cosine_lambda(total, warm, float(t["min_lr_frac"])))
    store = D.CropStore(sim, test, cc)
    log(f"[{run_id}] pool {D.pool_sizes(pool)} | hygiene {P['hygiene']} | {spe[0]} steps/epoch x {epochs} (batch {bs}, "
        f"{total} steps) | {cc['model']['timm']} tab {cc['tab'].get('enabled', True)}")
    torch.cuda.reset_peak_memory_stats()
    hist = []
    t_tr = time.time()
    for ep, plan in enumerate(plans):
        model.train()
        te, losses, seen = time.time(), [], 0
        for i, b in enumerate(iter_batches(store, plan, bs)):
            losses.append(train_step(model, opt, sched, b, dev, True, float(t["grad_clip"])))
            seen += len(b["y"])
            if (i + 1) % 100 == 0:
                log(f"   ep{ep} {i + 1}/{spe[ep]} loss {np.mean(losses[-100:]):.4f} "
                    f"{seen / (time.time() - te):.0f} img/s")
        dt = time.time() - te
        hist.append({"epoch": ep, "loss": float(np.mean(losses)) if losses else None, "sec": round(dt, 1),
                     "img_s": round(seen / max(dt, 1e-9), 1), "lr_end": float(opt.param_groups[0]["lr"])})
        log(f"   ep{ep} loss {hist[-1]['loss']:.4f} {dt:.0f}s ({hist[-1]['img_s']} img/s) "
            f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
    sec_train = time.time() - t_tr
    meta = {"run": run_id, "timm": cc["model"]["timm"], "tab": bool(cc["tab"].get("enabled", True)),
            "crop": cc["crop"], "epochs": epochs, "batch": bs, "steps": total, "config": cc, "data_fingerprint": fp}
    save_ckpt(out / "model.pt", model, meta)
    # scoring of the held-out rows: LOGO = the group's eval copy (copy 0), cross-fit = the fold's test modules
    t_pr = time.time()
    ev = pool["eval"]
    src = np.full(len(ev), pool["eval_src"], np.int8)
    full, vis = predict(model, store, src, ev, np.zeros(len(ev), np.int8), cc, dev, True)
    tab_ = sim if pool["eval_src"] == D.SRC_SIM else test
    cols = ["row", "key", "obj"] + (["group", "hot"] if pool["eval_src"] == D.SRC_SIM else ["fold", "pl"])
    pr = tab_.iloc[ev][cols].reset_index(drop=True)
    pr["run"] = run_id
    pr["cnr"] = full
    pr["cnr_vis"] = vis
    V.save_df(pr, pred_path(run_id))
    done = {"run": run_id, "pool": D.pool_sizes(pool), "hygiene": P["hygiene"], "epochs": epochs, "batch": bs,
            "steps": total, "history": hist, "sec_train": round(sec_train, 1),
            "sec_predict": round(time.time() - t_pr, 1),
            "sec_total": round(time.time() - t0, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "n_scored": int(len(ev)), "pred": str(pred_path(run_id)), "timm": cc["model"]["timm"],
            "data_fingerprint": fp, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    V.write_json(out / "DONE.json", done)
    log(f"[{run_id}] done: train {sec_train:.0f}s, scored {len(ev)} rows -> {pred_path(run_id)} "
        f"[{time.time() - t0:.0f}s]")
    return done


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="logo_G01 .. logo_G04 | cf_f0 .. cf_f4")
    ap.add_argument("--plan-only", action="store_true", help="CPU: pool / plan sizes and hygiene, no training")
    a = ap.parse_args(argv)
    D.parse_run(a.run)
    if a.plan_only:
        P = plan_run(a.run)
        n = [len(p["row"]) for p in P["plans"]]
        print(json.dumps({"run": a.run, "pool": D.pool_sizes(P["pool"]), "hygiene": P["hygiene"],
                          "items_per_epoch": n[0], "items_total": int(sum(n)),
                          "pos_share": float(np.mean(P["plans"][0]["y"])) if n[0] else None}, indent=1))
        return
    require_approval()                                     # before torch / CUDA are touched
    V.require_gpu_lock()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(f"[s6cnr_train] {a.run}: CUDA is not available (GPU step)")
    train_run(a.run)


if __name__ == "__main__":
    main()
