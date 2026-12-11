"""Throughput/VRAM benchmark for budget sizing: python bench_yolo.py {seg|obb} {EO|IR} imgsz batch"""
import sys, os, time, shutil
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np, common as C
arch, mod, imgsz, bs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); size = sys.argv[5] if len(sys.argv) > 5 else "x"
root = C.CACHE / f"bench_{arch}_{mod}"
shutil.rmtree(root, ignore_errors=True)
gt = C.load_gt(mod); st = list(C.stems("train"))[:160]
W, H = C.IMG_WH[mod]
for part, ss in (("train", st[:128]), ("val", st[128:])):
    (root / part / "images").mkdir(parents=True); (root / part / "labels").mkdir(parents=True)
    for s in ss:
        os.symlink(C.raw_path("train", mod, s), root / part / "images" / f"{s}.jpg")
        lines = []
        for o in gt[C.key_of("train", mod, s)]:
            c = 0 if o["label"] == "solar_panel" else 1
            q = np.asarray(o["points"]) if arch == "seg" else C.quad_from_points(o["points"])
            q = q / [W, H]
            lines.append(" ".join([str(c)] + [f"{v:.6f}" for v in q.clip(0, 1).ravel()]))
        (root / part / "labels" / f"{s}.txt").write_text("\n".join(lines))
(root / "data.yaml").write_text(f"path: {root}\ntrain: train/images\nval: val/images\nnames:\n  0: solar_panel\n  1: {C.ANOM[mod]}\n")
from ultralytics import YOLO
os.chdir(C.MODELS); m = YOLO(f"yolo11{size}-{arch}.pt")
t = time.time()
m.train(data=str(root / "data.yaml"), imgsz=imgsz, batch=bs, epochs=2, workers=8, project=str(root), name="run",
        plots=False, val=False, amp=True, verbose=False, cache=False)
import torch
print(f"BENCH {size} {arch} {mod} imgsz={imgsz} bs={bs}: {(time.time()-t)/2/128*1000:.1f} ms/img(train)  peakGB={torch.cuda.max_memory_reserved()/2**30:.1f}")
