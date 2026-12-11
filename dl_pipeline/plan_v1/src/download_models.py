"""Pre-download all pretrained weights used by plan_v1 (runs on training PC)."""
import os
os.chdir(os.path.expanduser("~/aicup/models"))
from huggingface_hub import snapshot_download
print(snapshot_download("google-bert/bert-base-chinese"), flush=True)
import timm
for n in ["convnext_large.fb_in22k_ft_in1k_384",
          "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
          "swin_large_patch4_window12_384.ms_in22k_ft_in1k"]:
    timm.create_model(n, pretrained=True); print(n, "ok", flush=True)
from ultralytics import YOLO
for w in ["yolo11x-seg.pt", "yolo11x-obb.pt"]:
    YOLO(w); print(w, "ok", flush=True)
print(snapshot_download("Qwen/Qwen2.5-VL-7B-Instruct"), flush=True)
print("ALLDONE", flush=True)
