# 重現最終提交檔 v99（已在 RTX 5090 / Linux 實測）

本文件說明如何從深度學習管線的輸出 `crack12_tmhot.json` 重現最終提交檔 `v99`。
**實測結果（RTX 5090 Laptop, Arch Linux）**：重現的 v99 與原提交檔比對，1,392 張圖、64,122 個物件中**僅 1 個不同**（來自 exp49 重訓灰階重建器的 GPU 非決定性，±1 框，與隊友 Windows 端結果一致）。

## 一、輸入
- 起點檔：`submissions/sub_v2_crack12_tmhot.json`（深度學習管線輸出，Public 0.8540；亦可用 HF 權重自行重跑前半管線產生）。
- 固定輸入（已含於 `postprocess/project/submissions/`）：v46、v59、v64、v80、v83、v84、v96。
- Public 證實熱斑清單：`postprocess/project/熱斑觀念整理/changes/*.json`（依排行榜回饋整理，見報告肆）。
- 官方測試圖：需自備，放成 `data/test/{EO,IR}/image/`、`data/train/IR/{image,label}/`（供 exp49 重建器訓練用）。
- 快取：`outputs/exp20_color.npz`（已含）；`crops.npy`(492MB)、`colour_feats.npz`(612MB) 可由 exp37/exp90 自動重生，或另行提供。

## 二、Linux 執行（本倉庫新增的移植層）
隊友後處理原於 Windows 開發、路徑寫死 `D:\project`、`D:\aicup_pv_baseline`。本倉庫提供透明路徑轉換層，不改原始邏輯：

```bash
# 1) 佈署重現樹（project、aicup_pv_baseline 兩資料夾 + 官方資料 symlink）
#    REPRO_BASE 下需有 project/ 與 aicup_pv_baseline/（即 postprocess/ 內兩資料夾）
export REPRO_BASE=/path/to/repro
# 2) 一鍵跑完 6 步 → v99
python postprocess/_linux_repro/run_shimmed.py "D:\project\複現\make_final.py"
# 輸出：project/複現/work/submissions/v99_drop_v36gray_on_v98.json，並自動與原 v99 逐框比對
```

- `winshim.py`：把 `D:\...` 路徑與 `shutil.copy*` 透明導向重現樹，並正規化分隔符。
- `make_final.py` 已加一行 Linux 相容修正（remap 正規化分隔符）。
- Windows 原生執行：直接 `python make_final.py`（見 `postprocess/project/複現/README.md`）。

## 三、六步（只改 label／成因句，框座標不動）
crack12_tmhot → exp48 → exp49（重建誤差+傅立葉雙閘門）→ exp50 → exp51 → exp112 → exp115 → **v99**。
全程「文字保護」避免任一成因句整句消失；每步 assert 框數與座標不變。

## 四、隨機差異
exp49 每次重訓灰階重建自編碼器（seed 0，但 GPU 非完全決定性），故重現 v99 有 **±1 框**差異。要完全一致需保存當時重建器權重。
