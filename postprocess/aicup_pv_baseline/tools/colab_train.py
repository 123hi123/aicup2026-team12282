# -*- coding: utf-8 -*-
"""在 Colab 訓練 PRB 偵測器，並把存檔備份到 Google Drive；斷線後重跑同一行指令就會從備份接著訓練。

    python tools/colab_train.py --work /content/outputs --backup /content/drive/MyDrive/aicup_pv/det_run --epochs 200

訓練參數和 pipeline.py 的 train-det 相同，差別：
  - 驗證集固定用 make_val_split.py 的 val_stems.txt（以 group 切分）。
  - 訓練中的檔案寫在本機磁碟，每 --interval 秒只把 last.pt、best.pt 與紀錄複製到 --backup；
    epoch_*.pt（200 個 epoch 共約 9 GB）不備份，避免塞滿 Drive。
  - --batch 預設依顯示記憶體決定（batch 8 約需 30 GB，Linux 超過就會 out of memory，所以留 1 GB 餘裕）。
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PRB = os.path.join(ROOT, "prb")
GB_PER_IMAGE = 3.75
STABLE_SECONDS = 20  # 這麼久沒變動才複製，避免備份到寫到一半的存檔
DONE = "done.txt"


def auto_batch():
    import torch
    if not torch.cuda.is_available():
        sys.exit("找不到 GPU：請到 Colab 的「執行階段 → 變更執行階段類型」選 GPU")
    gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    batch = max(2, min(8, int((gb - 1) / GB_PER_IMAGE)))
    print("顯示卡 {}，{:.1f} GB → batch {}".format(torch.cuda.get_device_name(0), gb, batch), flush=True)
    return batch


def backup_file(src, dst, force=False):
    """src 比備份新、而且已經不再變動時，才複製到 dst（先寫暫存檔再改名，中途斷線也不會弄壞舊備份）。"""
    if not os.path.exists(src):
        return
    st = os.stat(src)
    if not force and time.time() - st.st_mtime < STABLE_SECONDS:
        return
    if os.path.exists(dst) and os.stat(dst).st_mtime >= st.st_mtime:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync(run, backup, force=False):
    for rel in ("weights/last.pt", "weights/best.pt", "opt.yaml", "hyp.yaml", "results.txt", "train.log"):
        backup_file(os.path.join(run, rel), os.path.join(backup, rel), force)


def progress(log):
    """log 最後一行進度（tqdm 用 \\r 更新同一行）"""
    with open(log, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 2000))
        text = f.read().decode("utf-8", "replace")
    lines = [x.strip() for x in text.replace("\r", "\n").split("\n") if x.strip()]
    return lines[-1] if lines else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--val-stems", default=os.path.join(ROOT, "outputs", "val_split", "val_stems.txt"))
    ap.add_argument("--work", required=True, help="本機工作資料夾")
    ap.add_argument("--backup", required=True, help="Google Drive 上的備份資料夾")
    ap.add_argument("--epochs", type=int, default=200, help="只在第一次開始時有效；接續訓練沿用當初的設定")
    ap.add_argument("--batch", type=int, default=None, help="只在第一次開始時有效；預設依顯示記憶體決定")
    ap.add_argument("--img", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--interval", type=int, default=300, help="備份間隔（秒）")
    args = ap.parse_args()

    work, backup = os.path.abspath(args.work), os.path.abspath(args.backup)
    if os.path.exists(os.path.join(backup, DONE)):
        print("這次訓練已經完成，權重在", os.path.join(backup, "weights", "best.pt"))
        return
    run = os.path.join(work, "det_train", "pv")
    last = os.path.join(run, "weights", "last.pt")

    resume = os.path.exists(os.path.join(backup, "weights", "last.pt"))
    if resume and not os.path.exists(last):
        print("從備份接續訓練：", backup, flush=True)
        for rel in ("weights/last.pt", "weights/best.pt", "opt.yaml", "hyp.yaml", "results.txt"):
            backup_file(os.path.join(backup, rel), os.path.join(run, rel), force=True)

    ds = os.path.join(work, "yolo_ds")
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "labelme2yolo.py"), "--train-root", args.train_root,
                    "--out", ds, "--val-stems", args.val_stems], check=True)

    if resume:
        cmd = [sys.executable, "train.py", "--resume", last]
    else:
        batch = args.batch or auto_batch()
        cmd = [sys.executable, "train.py", "--weights", "yolo7.pt",
               "--cfg", "cfg/training/PRB_Series/PRB-FPN-CSP.yaml",
               "--data", os.path.join(ds, "pv.yaml"), "--hyp", "data/hyp.scratch.p5.yaml",
               "--epochs", str(args.epochs), "--batch-size", str(batch),
               "--img-size", str(args.img), str(args.img), "--adam", "--workers", "2",
               "--device", args.device, "--project", os.path.join(work, "det_train"), "--name", "pv", "--exist-ok"]
    print("$ " + " ".join(cmd), flush=True)

    os.makedirs(run, exist_ok=True)
    log = os.path.join(run, "train.log")
    with open(log, "ab") as f:
        p = subprocess.Popen(cmd, cwd=PRB, stdout=f, stderr=subprocess.STDOUT,
                             # Colab 的 MPLBACKEND 指向筆記本專用的後端，虛擬環境裡沒有，不改會在 import matplotlib 時失敗
                             env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", MPLBACKEND="Agg"))
    next_sync = time.time() + args.interval
    while p.poll() is None:
        time.sleep(min(5, args.interval))
        if time.time() >= next_sync:
            sync(run, backup)
            next_sync = time.time() + args.interval
            print(time.strftime("%H:%M:%S"), progress(log), flush=True)

    sync(run, backup, force=True)
    if p.returncode != 0:
        print(progress(log))
        sys.exit("訓練中斷（結束碼 {}），完整紀錄在 {}；已備份的進度可以重跑同一行指令接續".format(p.returncode, log))
    for name in os.listdir(run):  # 訓練曲線等結果圖表
        if os.path.isfile(os.path.join(run, name)) and not name.startswith("events."):
            backup_file(os.path.join(run, name), os.path.join(backup, name), force=True)
    with open(os.path.join(backup, DONE), "w", encoding="utf-8") as f:
        f.write(" ".join(cmd) + "\n")
    print("訓練完成，權重在", os.path.join(backup, "weights", "best.pt"))


if __name__ == "__main__":
    main()
