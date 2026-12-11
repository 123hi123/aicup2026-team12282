# -*- coding: utf-8 -*-
"""把訓練偵測器需要的程式與資料打包成一個 zip，上傳 Google Drive 給 Colab 用。

    python tools/make_colab_package.py --out colab/aicup_pv_colab.zip

只放訓練需要的東西：不含 .venv、outputs（val_stems.txt 除外）、測試集、附的權重與成因模型。
影像已經是 jpg，不再壓縮。
"""
import argparse
import os
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FILES = ["pipeline.py", "requirements.txt", "data/train_groups.csv",
         "outputs/val_split/val_stems.txt", "outputs/val_split/train_stems.txt"]
DIRS = ["prb", "tools", "reason", "data/train"]
SKIP_DIRS = {"__pycache__", "runs"}


def walk(rel):
    for d, subs, names in os.walk(os.path.join(ROOT, rel)):
        subs[:] = [s for s in subs if s not in SKIP_DIRS]
        for n in names:
            yield os.path.relpath(os.path.join(d, n), ROOT).replace("\\", "/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "colab", "aicup_pv_colab.zip"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    paths = FILES + [p for rel in DIRS for p in walk(rel)]
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in paths:
            kind = zipfile.ZIP_STORED if p.lower().endswith((".jpg", ".pt")) else zipfile.ZIP_DEFLATED
            z.write(os.path.join(ROOT, p), p, compress_type=kind)
    print("已寫入 {}（{} 個檔案，{:.0f} MB）".format(args.out, len(paths), os.path.getsize(args.out) / 1024 ** 2))


if __name__ == "__main__":
    main()
