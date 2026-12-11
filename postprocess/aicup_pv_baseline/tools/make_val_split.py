# -*- coding: utf-8 -*-
"""依 train_groups.csv 以 group 為單位，把訓練集切出本地驗證集，給 tools/local_score.py 評分用。

    python tools/make_val_split.py --train-root data/train --groups data/train_groups.csv --out outputs/val_split

同一個 group 的影格來自同一段連續拍攝，隨機依影像編號切的話，驗證影格在訓練集裡幾乎都有相似影格，分數會偏樂觀。
這裡改成整個 group 一起分到驗證集。成因少的群組只出現在少數 group 裡，所以會試很多個隨機種子，
挑「每個近似成因群組在驗證集都至少有 --min-per-group 筆，而且驗證集比例最接近 --val-ratio」的切法。

產出（都在 --out 底下）：
  val_stems.txt      驗證集影像編號（一行一個）
  train_stems.txt    其餘的影像編號
  gt.json            驗證集標註，格式同 submission（key 為 train/<EO|IR>/image/<檔名>）
  refs.json          只用 train 部分的 reason，依近似成因群組整理（local_score.py 當參考描述用）
  test/EO/image、test/IR/image
                     驗證影像的硬連結，可以直接當 pipeline.py 的 --test-root 跑 detect／dets／submit
                     （--no-link 不建立）

注意：附的偵測器與 Qwen 都是用整個訓練集訓練的，拿它們預測這份驗證集，分數仍會偏高。
要得到可信的數字，偵測器與 Qwen 都要只用 train_stems.txt 的影像重新訓練。
"""
import argparse
import collections
import csv
import json
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reason"))
from common import ANOMALY, MODS, approx_group, load_labelme  # noqa: E402


def read_groups(path, img_col=None, group_col=None):
    """回傳 {影像編號: group}。欄位名稱沒指定時自動猜（group 欄名含 group；影像欄名含 image/file/name/stem/id）。"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("{} 是空的".format(path))
    cols = list(rows[0].keys())
    if group_col is None:
        group_col = next((c for c in cols if "group" in c.lower()), None)
    if img_col is None:
        img_col = next((c for c in cols if c != group_col and any(
            k in c.lower() for k in ("image", "file", "name", "stem", "id"))), None)
    if group_col not in cols or img_col not in cols:
        sys.exit("看不出 {} 哪一欄是影像、哪一欄是 group（欄位：{}），請用 --img-col、--group-col 指定".format(path, cols))
    print("train_groups 欄位：影像 = {}、group = {}".format(img_col, group_col))
    out = {}
    for r in rows:
        stem = os.path.splitext(os.path.basename(r[img_col].strip().replace("\\", "/")))[0]
        out[stem] = r[group_col].strip()
    return out


def to_entry(W, H, objs):
    return {"width": W, "height": H, "objects": [
        dict({"label": o["label"], "points": o["points"]}, **({"reason": o["reason"]} if o["label"] in ANOMALY else {}))
        for o in objs]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/train")
    ap.add_argument("--groups", default="data/train_groups.csv")
    ap.add_argument("--img-col")
    ap.add_argument("--group-col")
    ap.add_argument("--out", default="outputs/val_split")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="以影像編號數計的目標比例")
    ap.add_argument("--min-per-group", type=int, default=3, help="每個近似成因群組在驗證集至少幾筆")
    ap.add_argument("--tries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-link", action="store_true", help="不建立 test/ 影像硬連結")
    ap.add_argument("--val-groups", help="直接指定驗證集的 group（逗號分隔，例如 G01,G03），不做隨機搜尋")
    args = ap.parse_args()

    ann = {}  # (mod, stem) -> (W, H, objs)
    for mod in MODS:
        d = os.path.join(args.train_root, mod, "label")
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".json"):
                ann[(mod, fn[:-5])] = load_labelme(os.path.join(d, fn))
    stems = sorted({s for _, s in ann})

    g_of = read_groups(args.groups, args.img_col, args.group_col)
    miss = [s for s in stems if s not in g_of]
    if miss:
        print("警告：{} 個影像編號不在 train_groups 裡，各自當成獨立的 group（例如 {}）".format(len(miss), miss[:3]))
    g_of = {s: g_of.get(s, "_solo_" + s) for s in stems}

    # 每個 group 的影像數與各近似成因群組的筆數
    g_imgs = collections.Counter(g_of.values())
    g_cause = collections.defaultdict(collections.Counter)
    all_cause = collections.Counter()
    for (mod, stem), (_, _, objs) in ann.items():
        for o in objs:
            if o["label"] in ANOMALY and o["reason"]:
                c = approx_group(o["label"], o["reason"])
                g_cause[g_of[stem]][c] += 1
                all_cause[c] += 1
    groups = sorted(g_imgs)
    print("影像編號 {} 個、group {} 個；近似成因群組：{}".format(len(stems), len(groups), dict(all_cause)))

    target = args.val_ratio * len(stems)
    rng = random.Random(args.seed)
    best = None  # (缺的群組數, 與目標比例的差, val groups)
    if args.val_groups:
        best = (0, 0, [g.strip() for g in args.val_groups.split(",")])
    for _ in range(0 if args.val_groups else args.tries):
        order = groups[:]
        rng.shuffle(order)
        val, n = [], 0
        for g in order:
            if n >= target:
                break
            val.append(g)
            n += g_imgs[g]
        vc = collections.Counter()
        tc = collections.Counter(all_cause)
        for g in val:
            vc.update(g_cause[g])
            tc.subtract(g_cause[g])
        # 驗證集每群要夠，train 也不能把某一群拿光
        short = sum(1 for c in all_cause if vc[c] < args.min_per_group or tc[c] <= 0)
        key = (short, abs(n - target), sorted(val))
        if best is None or key[:2] < best[:2]:
            best = key
        if short == 0 and abs(n - target) <= 0.02 * len(stems):
            break
    val_groups = set(best[2])
    val_stems = sorted(s for s in stems if g_of[s] in val_groups)
    train_stems = sorted(s for s in stems if g_of[s] not in val_groups)

    vc, refs = collections.Counter(), collections.defaultdict(collections.Counter)
    gt = {}
    for (mod, stem), (W, H, objs) in sorted(ann.items()):
        for o in objs:
            if o["label"] in ANOMALY and o["reason"]:
                c = approx_group(o["label"], o["reason"])
                if g_of[stem] in val_groups:
                    vc[c] += 1
                else:
                    refs[c][o["reason"]] += 1
        if g_of[stem] in val_groups:
            gt["train/{}/image/{}.jpg".format(mod, stem)] = to_entry(W, H, objs)

    os.makedirs(args.out, exist_ok=True)
    for name, lst in (("val_stems.txt", val_stems), ("train_stems.txt", train_stems)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write("\n".join(lst) + "\n")
    with open(os.path.join(args.out, "gt.json"), "w", encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False)
    with open(os.path.join(args.out, "refs.json"), "w", encoding="utf-8") as f:
        json.dump({c: [s for s, _ in v.most_common()] for c, v in sorted(refs.items())}, f, ensure_ascii=False, indent=1)

    if not args.no_link:
        for mod in MODS:
            dst = os.path.join(args.out, "test", mod, "image")
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst)
            src_dir = os.path.join(args.train_root, mod, "image")
            for fn in os.listdir(src_dir):
                if g_of.get(os.path.splitext(fn)[0]) in val_groups:
                    src, d = os.path.join(src_dir, fn), os.path.join(dst, fn)
                    try:
                        os.link(src, d)  # 硬連結：不佔空間，但不要直接修改這些影像
                    except OSError:
                        shutil.copy2(src, d)

    print("驗證集：group {} 個、影像編號 {} 個（{:.1%}）".format(len(val_groups), len(val_stems), len(val_stems) / len(stems)))
    for c in sorted(all_cause):
        flag = "" if vc[c] >= args.min_per_group and all_cause[c] - vc[c] > 0 else "  ← 不足"
        print("  {:<24} val {:4d} / 全部 {:4d}{}".format(c, vc[c], all_cause[c], flag))
    if best[0]:
        print("警告：試了 {} 種切法，仍有 {} 個成因群組在驗證集不足 {} 筆或在 train 被拿光；"
              "可以調 --val-ratio、--min-per-group 或 --seed".format(args.tries, best[0], args.min_per_group))
    print("已寫入 {}".format(os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
