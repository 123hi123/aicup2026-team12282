# AI CUP 2026 太陽能板瑕疵檢測與根因分析比賽 — TEAM_12282

本倉庫為競賽最終程式碼。**模型權重**（約 29 GB，25 個 YOLO 偵測器、ConvNeXt-L/Swin-L 裁切分類器、Qwen2.5-VL-7B LoRA adapter、HGB 成因模型等）放於 Hugging Face：
**https://huggingface.co/joeeeeeeeeeeeeee/aicup2026-team12282-weights**

最終得獎提交檔：`submissions/FINAL_v99_public0.8610_private0.8575.json`（Public 0.8610、Private 0.8575）。

---

## 1. 方案總覽（兩套程式碼串接）

```
EO/IR 測試影像
   │
   ├─ [A] 深度學習管線  dl_pipeline/
   │      plan_v1：EO 定位(YOLO11x-seg/obb)、EO 裁切分類(ConvNeXt-L+Swin-L)、
   │              Qwen2.5-VL-7B(LoRA) 成因、BERTScore 句庫（被 v2 唯讀繼承）
   │      plan_v2：IR 去趨勢灰階重訓(detrend3/pure_gray 三分支)、兩輪自訓練、
   │              抗削頂 IR 分類器 cls_ir_v3、角點共識、分域融合、v20 白點熱斑
   │   → 產出 sub_v2_crack12_tmhot.json（Public 0.8540）
   │
   └─ [B] 熱斑規則後處理  postprocess/
          exp48→exp49→exp50→exp51→exp112→exp115（只改 label，不動框座標）
       → 產出 v99（Public 0.8610 / Private 0.8575）＝最終檔
```

官方評分：`F1_TIoU = (TIoU_crack + TIoU_hotspot + TIoU_solar_panel)/3`；`總分 = 0.7×F1_TIoU + 0.3×F1_TEXT`。

---

## 2. 執行環境

- 硬體：單台筆電（Arch Linux, kernel 6.18）、Intel Core Ultra 9 275HX、62 GiB RAM、**NVIDIA RTX 5090 Laptop GPU 24 GB**。
- 軟體：Python 3.12.15、PyTorch 2.11.0+cu128（CUDA 12.8）、ultralytics 8.4.215、timm 1.0.31、transformers 4.57.6、peft 0.21.3、scikit-learn 1.9.1、opencv-python 5.0.0、numpy 2.3.5、bert-score 0.3.13。
- 完整套件清單見 `requirements.txt`。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> 說明：深度學習管線在 Linux 開發；`postprocess/` 為隊友於 Windows 開發，腳本內路徑寫死 `D:\project`、`D:\aicup_pv_baseline`（見下方 §5 重現說明）。

---

## 3. 資料目錄結構（官方資料，不隨本倉庫發布）

```
shared_data/
├── train/{EO,IR}/image/*.jpg          # 官方訓練影像
├── train/annotations/*.json           # 官方標註（含成因文字）
└── test/{EO,IR}/image/*.jpg           # 官方測試影像（696 組）
```

---

## 4. 從頭訓練到產生提交檔

### 4.1 深度學習管線（在備有 GPU 的機器）
```bash
# plan_v1（EO+IR 全套 5-fold，約 36 小時）
cd dl_pipeline/plan_v1 && bash src/run_v1.sh
# plan_v2（僅重訓 IR，唯讀繼承 v1 之 EO 成果；GPU 約 15 小時）
cd ../plan_v2 && bash src/run_v2.sh
# 產物：plan_v2 之提交檔；最終基底檔 sub_v2_crack12_tmhot.json
```
各階段寫 `logs/STAGE_*.DONE` 支援斷點續跑。權重落於 `plan_v1/checkpoints`、`plan_v2/checkpoints`（本倉庫不含，請自 Hugging Face 下載）。

### 4.2 熱斑規則後處理 → 最終 v99
```bash
# 依序重做 v63→v63f→v63g→v63h→v98→v99（約 2 分鐘，需 GPU 供 exp49 重建器）
python postprocess/project/複現/make_final.py
# 輸出：work/submissions/v99_drop_v36gray_on_v98.json
```

### 4.3 僅用已訓練權重做推論（不重訓）
1. 自 Hugging Face 下載權重，置於 `dl_pipeline/plan_v1/checkpoints`、`dl_pipeline/plan_v2/checkpoints`。
2. 跑 plan_v2 的推論階段（偵測 `infer_test`→候選融合→分類 `s3v2_infer --steps predict`→VLM `s4v2_vlm --steps infer`→融合 `s5v2_submit`）。
3. 對產出的基底檔跑 §4.2 的 `make_final.py` 得 v99。

---

## 5. 重現說明與已知限制（據實揭露）

- **±1 框隨機差**：`make_final.py` 步驟 2（exp49）每次重新訓練灰階重建自編碼器（seed 0，但 GPU 運算非完全可重現）；重做 v99 與原檔 64,122 物件中約差 1 框。要完全一致需保存當時重建器權重（目前未保存）。
- **固定輸入**：後處理讀入數個中間提交檔（v46、v59、v64、v80、v83、v84、v96 及深度學習底檔），這些尚未全部從原始影像重跑；深度學習底檔需以 HF 權重在乾淨環境重跑。
- **Public 排行榜回饋**：最終檔的部分熱斑批次取捨與選檔，是透過 Public 排行榜的分數回饋形成假設並實驗而得（批次層級的模型選擇，如 `changes/hotspot_add_v46.json`、`exp112/exp115` 門檻）；每張影像的框座標與偵測皆由自動模型與規則產生。另備不依賴排行榜的全自動管線 `postprocess/project/private_pipeline/private_rules.py`。
- **Windows 路徑**：`postprocess/` 腳本寫死 `D:\project`、`D:\aicup_pv_baseline`；於其他環境重現需對應調整，或將兩資料夾置於對應位置。

---

## 6. 目錄

| 路徑 | 內容 |
|---|---|
| `dl_pipeline/plan_v1/` | 第一階段（EO 定位/分類/VLM 成因）程式、設定、PLAN.md |
| `dl_pipeline/plan_v2/` | 第二階段（IR 重訓/自訓練/分類/融合/v20）程式、TRAINING_STRATEGY.md、v20 文件 |
| `postprocess/` | 熱斑規則後處理（exp 腳本、make_final.py、private_rules.py、工具） |
| `submissions/` | 最終 v99、深度學習基底檔 crack12_tmhot |
| `requirements.txt` | 訓練機實際套件版本 |

## 7. 外部資源與授權
YOLO11x（Ultralytics, AGPL-3.0）、ConvNeXt-L/Swin-L（timm）、Qwen2.5-VL-7B-Instruct、bert-base-chinese、PVF-10（非商業，Wang et al. 2024，最終未採用）。詳見最終報告第捌節。
