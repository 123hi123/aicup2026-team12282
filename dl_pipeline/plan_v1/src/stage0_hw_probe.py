# -*- coding: utf-8 -*-
"""Stage 0: hardware / software environment probe -> logs/hw_env.json

Records GPU (name, VRAM, driver, CUDA runtime, compute capability, BF16, power limits, temperatures/thresholds),
a short BF16/FP16 matmul self-test, CPU / RAM / disk, Python + key package versions, presence and size of the
shared data and pretrained weights, and a recommended batch/accumulation profile (24 GB vs 32 GB VRAM).

    flock /tmp/aicup_gpu.lock python src/stage0_hw_probe.py [--force] [--no-bench]
(the matmul self-test touches the GPU for ~3 s, hence the lock)
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import re
import shutil
import socket
import subprocess
import time

import common

OUT = common.LOGS / "hw_env.json"
SMI_FIELDS = ["name", "memory.total", "driver_version", "power.limit", "power.default_limit", "power.max_limit",
              "power.min_limit", "enforced.power.limit", "temperature.gpu", "clocks.max.sm", "clocks.max.memory",
              "pcie.link.gen.max", "pcie.link.width.max", "compute_cap", "vbios_version", "persistence_mode",
              "pstate", "power.draw", "utilization.gpu", "memory.used"]
PACKAGES = ["torch", "torchvision", "ultralytics", "timm", "transformers", "peft", "accelerate", "bert_score",
            "tokenizers", "safetensors", "huggingface_hub", "numpy", "scipy", "sklearn", "pandas", "pyarrow",
            "shapely", "cv2", "PIL", "matplotlib", "yaml", "psutil"]


def sh(cmd: list, timeout: int = 30) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:                                   # noqa: BLE001 - probe must never crash
        return f"ERROR: {e}"


def _num(v: str):
    v = v.strip()
    m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?)\s*(MiB|W|MHz|C|%)?\s*$", v)
    if m:
        x = float(m.group(1))
        return int(x) if x.is_integer() and m.group(2) in ("MiB", "MHz", "%", None) else x
    return None if v in ("[N/A]", "N/A", "[Not Supported]") else v


def nvidia_smi() -> dict:
    out = {}
    q = sh(["nvidia-smi", f"--query-gpu={','.join(SMI_FIELDS)}", "--format=csv,noheader,nounits"])
    lines = [ln for ln in q.splitlines() if ln.strip()]
    if not lines or q.startswith("ERROR"):
        return {"error": q.strip() or "nvidia-smi returned nothing"}
    out["gpus"] = [{f: _num(v) for f, v in zip(SMI_FIELDS, ln.split(","))} for ln in lines]
    # detailed power / temperature sections (thresholds are only exposed via -q)
    for sec in ("POWER", "TEMPERATURE"):
        txt = sh(["nvidia-smi", "-q", "-d", sec])
        d = {}
        for ln in txt.splitlines():
            if ":" in ln and not ln.strip().startswith(("=", "Timestamp", "Attached")):
                k, v = ln.split(":", 1)
                if v.strip():
                    d[k.strip()] = v.strip()
        out[f"q_{sec.lower()}"] = d
    head = sh(["nvidia-smi"]).splitlines()
    out["header"] = next((ln.strip(" |") for ln in head if "Version" in ln), None)
    return out


def torch_info(bench: bool) -> dict:
    try:
        import torch
    except ImportError as e:
        return {"error": str(e)}
    info = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count()}
    if not torch.cuda.is_available():
        return info
    p = torch.cuda.get_device_properties(0)
    info.update({"device_name": p.name, "total_memory_gb": round(p.total_memory / 2**30, 2),
                 "sm_count": p.multi_processor_count, "capability": f"{p.major}.{p.minor}",
                 "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                 "tf32_matmul_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
                 "arch_list": torch.cuda.get_arch_list()})
    free, total = torch.cuda.mem_get_info()
    info["mem_free_gb_at_probe"] = round(free / 2**30, 2)
    if bench:
        res = {}
        n = 8192
        for name, dt in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp32_tf32", torch.float32)):
            try:
                torch.backends.cuda.matmul.allow_tf32 = name == "fp32_tf32"
                a = torch.randn(n, n, device="cuda", dtype=dt)
                b = torch.randn(n, n, device="cuda", dtype=dt)
                for _ in range(3):
                    c = a @ b
                torch.cuda.synchronize()
                t = time.time()
                it = 20
                for _ in range(it):
                    c = a @ b
                torch.cuda.synchronize()
                dtm = time.time() - t
                res[name] = {"tflops": round(2 * n ** 3 * it / dtm / 1e12, 1), "finite": bool(torch.isfinite(c).all())}
                del a, b, c
            except Exception as e:                           # noqa: BLE001
                res[name] = {"error": str(e)}
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.empty_cache()
        info["matmul_bench_8192"] = res
    return info


def cpu_ram_disk() -> dict:
    import psutil
    model = None
    try:
        for ln in open("/proc/cpuinfo", encoding="utf-8"):
            if ln.startswith("model name"):
                model = ln.split(":", 1)[1].strip()
                break
    except OSError:
        model = platform.processor()
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    freq = psutil.cpu_freq()
    disks = {}
    for name, p in (("aicup_root", common.ROOT), ("home", os.path.expanduser("~")), ("tmp", "/tmp")):
        try:
            u = shutil.disk_usage(p)
            disks[name] = {"path": str(p), "total_gb": round(u.total / 1e9, 1), "free_gb": round(u.free / 1e9, 1)}
        except OSError as e:
            disks[name] = {"path": str(p), "error": str(e)}
    return {"cpu_model": model, "logical_cores": os.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
            "cpu_max_mhz": round(freq.max, 0) if freq else None, "ram_total_gb": round(vm.total / 2**30, 1),
            "ram_available_gb": round(vm.available / 2**30, 1), "swap_total_gb": round(sw.total / 2**30, 1),
            "disk": disks}


def versions() -> dict:
    out = {"python": platform.python_version(), "executable": os.sys.executable}
    for p in PACKAGES:
        try:
            m = importlib.import_module(p)
            out[p] = getattr(m, "__version__", "?")
        except Exception as e:                               # noqa: BLE001
            out[p] = f"MISSING ({type(e).__name__})"
    return out


def data_check() -> dict:
    D = common.DATA

    def n(p, pat="*"):
        return len(list(p.glob(pat))) if p.exists() else 0
    out = {"shared_data": str(D), "shared_data_writable": os.access(D, os.W_OK),
           "train": {f"{m}_{s}": n(D / "train" / m / s, "*.jpg" if s == "image" else "*.json")
                     for m in common.MODS for s in ("image", "label")},
           "test": {f"{m}_image": n(D / "test" / m / "image", "*.jpg") for m in common.MODS},
           "test_images_csv_rows": len(common.test_keys()) if (common.EVAL_KIT / "test_images.csv").exists() else 0,
           "train_groups_rows": len(common.groups()) if (D / "supplement" / "train_groups.csv").exists() else 0}
    exp = {"EO_image": 1046, "IR_image": 1046, "EO_label": 1046, "IR_label": 1046}
    out["train_ok"] = all(out["train"].get(k) == v for k, v in exp.items())
    out["test_ok"] = out["test"] == {"EO_image": 696, "IR_image": 696} and out["test_images_csv_rows"] == 1392
    files = {"official_prb_best_pt": common.BASELINE / "prb" / "runs" / "train" / "pv" / "weights" / "best.pt",
             "official_qwen_reason": common.BASELINE / "weights" / "qwen_reason" / "model.safetensors",
             "make_submission_py": common.EVAL_KIT / "make_submission.py"}
    out["files"] = {k: {"path": str(p), "exists": p.exists(), "mb": round(p.stat().st_size / 1e6, 1) if p.exists() else None}
                    for k, p in files.items()}
    hub = os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface")) + "/hub"
    out["hf_cache_models"] = sorted(x for x in os.listdir(hub) if x.startswith("models--")) if os.path.isdir(hub) else []
    out["pretrained_dir"] = {"path": str(common.MODELS),
                             "files": sorted(p.name for p in common.MODELS.glob("*")) if common.MODELS.exists() else []}
    return out


def batch_profile(vram_gb: float | None) -> dict:
    c = common.cfg()
    s2 = (c.get("stage2") or {}).get("models") or {}
    s3 = (c.get("stage3") or {}).get("archs") or {}
    s4 = (c.get("stage4") or {}).get("vlm") or {}
    big = vram_gb is not None and vram_gb >= 30
    prof = {
        "vram_gb": vram_gb, "profile": "32GB" if big else "24GB",
        "rule": "batches in configs/v1.yaml were sized on this 24 GB card; on >=30 GB cards double the batch of "
                "memory-bound jobs and halve gradient accumulation (keep the effective batch)",
        "stage2_yolo": {k: {"imgsz": v.get("imgsz"), "batch": (v.get("batch", 1) * 2 if big else v.get("batch"))}
                        for k, v in s2.items()},
        "stage3_crop_cls": {k: {"batch": (v.get("batch", 1) * 2 if big else v.get("batch")), "precision": "bf16 autocast"}
                            for k, v in s3.items()},
        "stage4_vlm": {"model": s4.get("model"), "precision": "bf16 + LoRA, gradient checkpointing",
                       "per_device_batch": 2 if big else 1,
                       "grad_accum": max(1, int(s4.get("grad_accum", 8)) // (2 if big else 1))},
        "bertscore": {"batch_size": 256 if big else 128},
    }
    return prof


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-bench", action="store_true", help="skip the short GPU matmul self-test")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"{OUT} exists - skip (use --force)")
        return
    with common.timed("stage0_hw_probe"):
        smi = nvidia_smi()
        tor = torch_info(bench=not args.no_bench)
        vram = tor.get("total_memory_gb")
        env = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "hostname": socket.gethostname(),
            "os": {"platform": platform.platform(), "kernel": platform.release(),
                   "distro": next((ln.split("=", 1)[1].strip().strip('"') for ln in
                                   open("/etc/os-release", encoding="utf-8") if ln.startswith("PRETTY_NAME")), None)
                   if os.path.exists("/etc/os-release") else None},
            "gpu_nvidia_smi": smi, "torch": tor, "host": cpu_ram_disk(), "versions": versions(),
            "data": data_check(), "recommended_batch": batch_profile(vram),
            "env_vars": {k: v for k, v in os.environ.items()
                         if k.startswith(("CUDA", "HF_", "TRANSFORMERS", "PYTORCH", "AICUP", "OMP_"))},
        }
        g0 = (smi.get("gpus") or [{}])[0]
        env["summary"] = {
            "gpu": g0.get("name"), "vram_gb": vram, "driver": g0.get("driver_version"),
            "cuda_runtime": tor.get("cuda_runtime"), "torch": tor.get("torch"), "bf16": tor.get("bf16_supported"),
            "power_limit_w": g0.get("power.limit") or g0.get("enforced.power.limit"),
            "power_max_limit_w": g0.get("power.max_limit"), "temp_c": g0.get("temperature.gpu"),
            "cpu": env["host"]["cpu_model"], "cores": env["host"]["logical_cores"], "ram_gb": env["host"]["ram_total_gb"],
            "disk_free_gb": env["host"]["disk"]["aicup_root"].get("free_gb"),
            "data_ok": env["data"]["train_ok"] and env["data"]["test_ok"],
            "batch_profile": env["recommended_batch"]["profile"],
            "bf16_tflops_8192": ((tor.get("matmul_bench_8192") or {}).get("bf16") or {}).get("tflops"),
        }
    common.write_json(OUT, env)
    common.mark_done("STAGE_0_HW", env["summary"])
    for k, v in env["summary"].items():
        print(f"  {k:18s} {v}")


if __name__ == "__main__":
    main()
