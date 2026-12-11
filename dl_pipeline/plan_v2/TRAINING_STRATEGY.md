# plan_v2 最終訓練策略總整理（依實際程式碼與實跑結果）

> 本文件描述的是「實際跑完的程式碼與設定」，不是計畫。來源為 `plan_v2/src`、`plan_v2/configs/v2.yaml`（`schedule: reduced`）、被 import 的唯讀 `plan_v1/src` 與 `plan_v1/configs/v1.yaml`，以及訓練機 `biglaptop:~/aicup/plan_v2` 上的 `checkpoints/*/args.yaml`、`train_info.json`、`DONE.json`、`logs/`、`diagnostics/`。
> 程式碼與 `PLAN.md` / `SCHEMAS_V2.md` 不一致時，以程式碼為準。無法確認的項目標示為「未驗證」。
> 本機與訓練機的 `plan_v2/src/*.py`、`configs/v2.yaml`、`plan_v1/src/*.py`、`configs/v1.yaml` 經 md5 比對完全相同（2026-11-23 查核）。
> 整理日期：2026-11-23。

任務：AI CUP 2026 太陽能板缺陷偵測。EO 影像輸出 `solar_panel` + `crack`，IR 影像輸出 `solar_panel` + `hotspot`，每個異常物件另需一句中文成因敘述。

---

## 1 總覽

### 1.1 流程階段

| 階段 | 腳本 | 做什麼 | 產物 | 來源 |
|---|---|---|---|---|
| S0 | `s0v2_setup.py` | 繼承 v1 產物（symlink）、重建嚴格 segment-atomic 5-fold | `splits/folds_v2_strict.json`、`inherited/` | v2 新做 |
| S1 | `s1v2_cache.py`、`s1v2_thermal.py` | IR 快取（`ir_detrend3`、`ir_pure_gray`、AGC 副本）、`thermal_v3` 模組特徵、Stage-1 驗證閘門 | `cache/ir_*`、`diagnostics/thermal_v3_validation.md` | v2 新做（CPU） |
| S2 | `s2v2_data.py`、`s2v2_detect.py`、`s2v2_pseudo.py`、`s2v2_candidates.py`、`v2_corner.py` | IR 偵測器 round 1 → 測試集 pseudo-label → round 2 微調 → 候選融合與角點共識 | `checkpoints/det_ir_*`、`cache/pseudo_labels_ir/`、`oof/`、`test_preds/` | v2 重訓（僅 IR） |
| S3 | `s3v2_crops.py`、`s3v2_train.py`、`s3v2_infer.py` | IR 模組裁切分類器（convnext + swin）、表格 HGB、Platt 校正 | `checkpoints/cls_ir_v3/`、`crop_cls_probs.parquet` | v2 重訓（僅 IR） |
| S4 | `s4v2_features.py`、`s4v2_clf.py`、`s4v2_vlm.py`、`s4v2_mbr.py` | 成因分類器（HGB）、VLM 推論（重用 v1 adapter）、融合、MBR 選句 | `checkpoints/vlm_reason_v2/` | 分類器 v2 新訓；VLM 不重訓 |
| S5 | `s5v2_search.py`、`s5v2_decide.py`、`s5v2_guard.py`、`s5v2_submit.py`、`s5v2_audit.py`、`s5v2_report.py` | 決策參數搜尋、門檻、rescue、count guard、cliff guard、輸出提交檔與報告 | `submissions/sub_v2_*.json`、`diagnostics/v2_full_report.md` | v2 新做 |
| V | `run_v2.sh` 內的 `V_check` | 驗證 | `diagnostics/run_v2_check.json` | v2 |

### 1.2 繼承 v1 與 v2 重訓的分界

| 元件 | 狀態 | 說明 |
|---|---|---|
| 黑底遮罩、偽彩色反推灰階（`ir_gray`）、EO 眩光正規化 | 繼承 v1 快取 | v2 不重算；`ir_gray` 是 v2 所有 IR 輸入的唯一基底 |
| EO 偵測器（yolo11x-seg / -obb） | 繼承 v1 | 在 v1 的 fold 上訓練（38/166 個 segment 被切開，有洩漏） |
| EO 裁切分類器 | 繼承 v1 | 列直接複製，標記 `oof_leaky_v1=True`，不做 Platt |
| 句庫（129 句、BERTScore 矩陣、成因聚類）| 繼承 v1 | 透過 `inherited/v1_bertbank` |
| VLM LoRA adapter（Qwen2.5-VL-7B） | 繼承 v1 | `stage4.vlm.mode: reuse_v1`，只用 fold 0、1 的 adapter |
| fold 切分 | v2 重做 | 嚴格 segment-atomic |
| IR 前處理（`ir_detrend3`、AGC 模擬）、`thermal_v3` | v2 新做 | |
| IR 偵測器 3 分支 x 5 fold x 2 round | v2 重訓 | |
| IR 裁切分類器 2 架構 x 5 fold | v2 重訓 | |
| IR 成因分類器（HGB）、融合權重、MBR 參數 | v2 新訓 | |
| Stage 5 決策參數 | v2 重新搜尋 | EO 的分數權重與門檻凍結為 v1 值 |

### 1.3 硬體與實測時間

| 項目 | 值 |
|---|---|
| 訓練機 | `ssh biglaptop`，NVIDIA GeForce RTX 5090 Laptop GPU，24463 MiB（遠端 `nvidia-smi`） |
| 排程 | `schedule: reduced`（`v2.yaml:8`） |
| 實測總時間 | 15h17m |
| S2 | 10h21m |
| S3 | 3h45m |
| S4 | 0h44m |
| S5 | 0h27m |
| S0 + S1 | CPU；實測 `S0_setup` 23 s（2026-11-19）、最終一次 Stage 1 重建 2m18s（`S1_cache` 2m03s + `S1_thermal` 15 s，2026-11-22 15:38；`logs/run_v2.log`）。不計入上列 15h17m |

GPU 步驟嚴格循序執行，每步持有 `/tmp/aicup_gpu.lock`（`run.gpu_lock`）。本機沒有 GPU，所有訓練與推論都在 biglaptop 上跑。

---

## 2 資料與切分

### 2.1 資料集事實

| 項目 | 值 | 來源 |
|---|---|---|
| 訓練影像對（EO+IR） | 1046 | `s0v2_setup.py:36`、`logs/STAGE_1.DONE` |
| 測試影像對 | 696 | `logs/STAGE_1.DONE` |
| 影像大小 | EO 1920x1080、IR 640x512（全部） | v1 `common.py:59` |
| 訓練 IR 領域 | 1046 灰階、0 偽彩色 | v1 `cache/ir_palette_info.json` |
| 測試 IR 領域 | 496 灰階、200 偽彩色（全部擬合為 `ironbow`） | 同上 |
| EO 標註 | solar_panel 29553、crack 352（258 張影像） | `diagnostics/folds_v2_audit.json` |
| IR 標註 | solar_panel 26257、hotspot 444（428 張影像） | 同上 |
| hotspot 所在群組 | G01 7、G02 190、G03 31、G04 216（只有 4 個群組有） | `thermal_v3_validation.md` |
| 偽彩色測試影像的模組數 | 28-112、中位數 91 | 僅見於 contract D5 與 `v2.yaml:326` 的註解（28-112），未驗證 |

關鍵事實：**訓練集完全沒有偽彩色 IR，測試集有 200 張**。v2 的 AGC 模擬、`ir_detrend3`、自我訓練都是為了這個領域落差而設計。

各群組訓練影像數（`supplement/train_groups.csv`）：

| G01 | G02 | G03 | G04 | G05 | G06 | G07 | G08 | G09 | G10 | G11 | G12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 288 | 197 | 23 | 305 | 11 | 4 | 58 | 7 | 18 | 72 | 40 | 23 |

G05-G12 為純正常群組（沒有異常），在多處取樣中被加權。

分層用的成因代理（`folds_v2_strict.json` 的 `per_fold.causes` 加總）：

- crack：破裂影響導電 286、表層局部破損 58、外力撞擊 8。
- hotspot：模組板破裂 199、隱裂或電性異常 190、旁路二極體或電池串 38、電池片裂紋 17。

### 2.2 嚴格 segment-atomic 5-fold（`s0v2_setup.py`；`stage0.folds`）

| 步驟 | 實作 | 參數 |
|---|---|---|
| 場景距離 | 灰階 + 前景遮罩的縮圖（EO 64x36、IR 40x32 格），平均絕對差，在位移 ±3 格內取最小，EO 與 IR 取平均；只在同群組內比 | `scene_shift: 3`；v1 `stage1_folds_preproc.py:133-178` |
| segment | complete linkage 門檻 0.12，再與 single link 門檻 0.02 聯集 | `scene_cluster_thr: 0.12`、`scene_dup_thr: 0.02` |
| unit | 門檻 0.06 | `scene_unit_thr: 0.06` |
| 原子單位 | segment（整個 segment 必在同一 fold） | `atomic_unit: segment` |
| 平衡目標 | v1 多目標平衡器：影像權重 4、crack/hotspot 數量權重 3，另含群組、成因、敘述；G03/G04/G07 視為稀有；任一 fold 沒有 crack 或 hotspot 罰 100 | |
| 洩漏項 | `leak_weight: 6.0` x 被切斷的連結比例 | |
| 最佳化 | `restarts: 96` 取最佳，seed 2026 | 結果：cost 8.257、balance 6.338、cut link fraction 0.320 |

結果：340 個 unit 巢狀於 166 個 segment；segment 為重新計算且與 v1 相同（`segments_source: recomputed`）；最大 segment 有 90 張影像（G02）。

稽核（`diagnostics/folds_v2_audit.json`）：

| 指標 | v2 strict | v1 |
|---|---|---|
| 被切到不同 fold 的 segment | 0/166 | 38/166 |
| 被切開的 unit | 0/340 | 未回報 |
| 跨 fold 影像對比例，D < 0.03 | 0.0008（2/2651） | 0.0057 |
| 跨 fold 影像對比例，D < 0.06 | 0.0324（268/8272） | 0.0754 |
| 跨 fold 影像對比例，D < 0.12 | 0.3131（7162/22872） | 0.389 |

相對 v1 有 787 張影像換了 fold。沒有任何成因只存在單一 fold（`single_fold_causes: []`）。

各 fold 內容：

| Fold | 影像 | crack | hotspot | panel EO | panel IR | hotspot segment | crack segment |
|---|---|---|---|---|---|---|---|
| 0 | 214 | 67 | 63 | 3614 | 3431 | 8 | 8 |
| 1 | 206 | 90 | 69 | 4298 | 3429 | 7 | 2 |
| 2 | 206 | 64 | 74 | 3832 | 3602 | 8 | 3 |
| 3 | 217 | 67 | 112 | 8130 | 6322 | 7 | 6 |
| 4 | 203 | 64 | 126 | 9679 | 9473 | 6 | 7 |

注意：fold 3、4 的 hotspot 與 panel 數約為 fold 0-2 的兩倍；G02 不在 fold 2；fold 1 只有 2 個 crack segment。

---

## 3 資料前處理

**重點：CLAHE 與眩光正規化只用在 EO。IR 不做 CLAHE、也不做任何全域拉伸或色調改變（沒有分位數對齊、沒有 P1-P99 拉伸）；`stage1.detrend.ch0_mode: raw`，IR 的 ch0 是未更動的反推灰階。**

**AGC 模擬不是前處理：它只用來產生訓練用的強化影像（第 4 節）與訓練集的驗證副本（view `agc`）。測試影像從不經過 AGC 模擬，測試 IR 只走「遮罩 → 偽彩色反推灰階（v1，繼承）→ `ir_detrend3` / `ir_pure_gray`」。**

### 3.1 黑底遮罩（v1，繼承；EO 與 IR 共用）

| 項目 | 值 | 來源 |
|---|---|---|
| 前景定義 | `max(R,G,B) > 14` | `black_thr: 14`（v1.yaml `stage1`）；`preproc.py:149-154` |
| 清理 | 只移除面積小於 20 px 的 8-連通碎點 | `mask_min_area: 20`；`mask_open: 0`（關閉）；`mask_fill_holes` 不在 v1.yaml，程式預設 0（關閉，`preproc.py:134`） |
| 快取 | `plan_v1/cache/masks/{train,test}/{EO,IR}`，共 1742 + 1742 張 | v2 以 `v2common.load_mask` 讀取，缺檔直接報錯 |
| 與 GT 聯集的 IoU（訓練） | EO 平均 0.999999；IR 平均 0.9978、中位數 0.9991、最小 0.950 | |
| 平均前景比例 | EO 訓練 0.380 / 測試 0.496；IR 兩者皆 0.53 | |

### 3.2 EO：眩光正規化（v1 `eo_glare_norm`，`preproc.py:185-230`；僅 EO）

呼叫點共四處，全部是 EO 路徑：v1 `stage1_folds_preproc.py:631`（快取）、`stage2_data.py:206`（`stage1_transform`，`mod == "EO"` 分支，用於貼圖後的影像）、`stage2_data.py:463`（合成眩光影像）、`stage3_crops.py:335`（眩光裁切）。沒有任何 IR 路徑呼叫它。

| 項目 | 值 |
|---|---|
| 作用通道 | LAB 的 L，統計量只取遮罩內；a/b 不動；背景強制為 0 |
| 自適應 knee | `clip(Q0.85(L|mask), 0.80, 0.95)`（`knee: 0.80` 在 v1.yaml；`knee_quantile` 0.85、`knee_max` 0.95 為 `preproc.py` 的程式預設） |
| soft-knee | `ratio: 0.35`（v1.yaml）、`knee_width` 0.08（程式預設） |
| 有界 CLAHE | `clahe_clip: 1.6`、`clahe_tiles: 8`、`clahe_blend: 0.5`；背景以遮罩內中位數填補；上限為 `knee + ratio*(1-knee)` |
| 快取 | `plan_v1/cache/eo_glare_norm` |

實測（`stage1_image_stats.parquet`）：眩光比例（L > 0.94）訓練 0.083 → 0.046、測試 0.100 → 0.059；平均 `knee_eff` 訓練 0.864 / 測試 0.870；梯度比（訓練）在眩光區 0.80、在 crack 多邊形內 1.18（裂縫對比保留或增加）。

v2 不重算 EO。EO 偵測器、EO 分類器與它們的 OOF / 測試表都原樣繼承（`s0v2_setup.py:39-52`）。

### 3.3 IR：偽彩色偵測與調色盤反推（v1 `preproc.ir_to_gray`，`preproc.py:361-400`）

| 步驟 | 實作 |
|---|---|
| 判定偽彩色 | 遮罩內 `|R-G|+|G-B|` 的平均 > `ir_thermal.color_thr: 2.0`。v2 由 v1 `ir_palette_info.json` 讀旗標（`v2common.py:478`） |
| 灰階影像 | BT.601 luma |
| 偽彩色影像 | 與 10 個調色盤（`ironbow` + 9 個 matplotlib colormap）比對：最多取 20000 個遮罩內像素，KD-tree 最近色距離的中位數；最佳者誤差 < `palette_max_err: 18.0` 才接受，否則退回 luma |
| 反推方法 `palette_fused`（`preproc.py:338-358`） | luma 反函數（sigma 1.5）與最近色索引（sigma 6.0）的精度加權融合；兩者差超過 3 sigma 時只用 luma |
| `ironbow` LUT | 以測試偽彩色軌跡擬合的 31 個控制點，弧長重取樣為 256（`preproc.py:239-245`） |
| 輸出 | 單通道灰階，背景 0，遮罩內值至少 15；快取於 `plan_v1/cache/ir_gray` |

實測：200 張測試偽彩色影像全部為 `ironbow`、方法 `palette_fused`，誤差平均 5.51（4.22-6.34），無退回。

反推後仍有領域差異：灰階中位數在測試偽彩色為 165、測試灰階 155.5、訓練 169；遮罩內 >= 240 的比例在測試偽彩色為 5.3%，訓練為 0.02%。也就是說，偽彩色影像反推後仍帶有相機 AGC 造成的高對比與飽和，這是 3.5 的 AGC 模擬要重現的對象。

### 3.4 IR：`ir_detrend3` 三通道（`v2_preproc.py:218-296`；`stage1.detrend`）

模組尺度估計（`v2_preproc.py:82-149`）：

- 使用繼承的 v1 IR 候選框（`inherited/v1_eo_det_oof/{oof,test}_candidates.parquet`），條件 `f_vote >= 0.75` 且 `mask_frac >= 0.5`。不使用標註；訓練與測試用同一估計器。
- 至少 `scale_min_quads: 2` 個四邊形時，尺度 = 短邊與長邊的中位數。
- 否則退回遮罩法：2 x 距離轉換最大值，面積加權中位數，裁到 [6, 320] px，長邊 = 1.5 x 短邊。
- 實跑（`cache/ir_detrend_info.parquet`）：訓練 1046/1046、測試 694/696 用四邊形；2 張測試灰階影像（`test_164`、`test_400`）退回遮罩法。短邊/長邊中位數：訓練 126.8/200.1 px，測試 69.0/113.1 px。

共用增益代理：`s_norm = clip(遮罩內 IQR / 1.349, 8, 60)`，`iqr_floor: 2.0`。

| 通道 | 實際實作 | 參數 |
|---|---|---|
| ch0 | `ch0_mode: raw`：未更動的反推灰階，裁到 [15, 255]，增益 1.0。**沒有分位數對齊、拉伸或 CLAHE** | `q_lo/q_hi/t_lo/t_hi` 有記錄但未使用 |
| ch1（相對升溫） | `128 + rise_scale * (g - B) / s_norm`，裁到 [1, 255]；`B` 為遮罩正規化的高斯背景 | `rise_scale: 40`；sigma = `sigma_mult: 1.0` x 短邊，裁到 [6, 320] px；sigma >= 24 px 時在 `sigma // 12` 倍降採樣的網格上模糊 |
| ch2（團塊） | `blob_scale * tophat / s_norm`，裁到 [0, 255]；灰階（背景以中位數填補）先 open、再 close、再 white top-hat | `blob_scale: 36`；open 直徑 = 0.12 x 短邊（[3, 5]）；close 直徑 = 0.15 x 短邊（[3, 9]）；top-hat 直徑 = 0.90 x 短邊（至少 7、奇數）。實跑中位數：open 5、top-hat 115（訓練）/ 63（測試） |

三個通道的背景皆為 0。AGC 副本與訓練用 twin 沿用原圖的尺度（`load_scale`）。

為何 ch0 用 raw：隊友的實驗顯示，在上色後的驗證 IR 上用官方偵測器，全域 P1-P99 拉伸使 hotspot F1 下降 0.10、CLAHE 下降 0.17；調色盤反推則可恢復到灰階的表現。（此數字來自隊友實驗，本文未重現。）

注意：`v2_preproc.py:9` 與 `:222` 的 docstring 仍寫 "quantile-aligned"，實際執行的是 `:254-256` 的 raw 路徑。

### 3.5 IR：純灰階分支與 AGC 副本

- `ir_pure_gray`：v1 `ir_gray` 背景歸零後複製成 3 通道（`s1v2_cache.py:142-146`），供 `obbg` 分支使用（`stage2.branches.obbg.input: pure_gray`）。它不是新的反推。
- 決定性 AGC 評估副本（view `agc`，只對訓練集；`v2_preproc.eval_copy` / `agc_sim`）：用訓練灰階影像模擬「偽彩色相機」的外觀，作為沒有真實偽彩色標註時的驗證代理，也是分類器 twin 交換（4.3）的來源。它是資料強化 / 驗證用的合成影像，不是測試時的前處理；測試集沒有 AGC 副本（見下方快取表）。訓練偵測器用的 AGC twin 另外以不同亂數產生（4.2）。

| 步驟 | 參數 |
|---|---|
| 色調曲線 | IQR 目標 U(45, 70)，`k_max: 3.5`，中位數移到 U(158, 180) |
| 冷端 | q0.25 以下的斜率 = k x U(0.5, 0.8) |
| 飽和 knee | q0.75 以上，使 U(0.035, 0.085) 的像素達到 240；k2 在 [0.6, 3.0] |
| 上色 | ironbow（`eval_copy.p_ironbow: 1.0`） |
| JPEG | 品質 U{60..95} |
| 反推 | v1 `ir_to_gray`（與測試相同路徑） |
| RNG | `default_rng([2026, stem 編號, 7])` |

實跑（`cache/ir_agc/agc_info.parquet`）：1046 張副本，全部 ironbow，k 中位數 1.47，JPEG 品質中位數 78。其中 14 張因 `ir_to_gray` 退回 luma，改以已知調色盤強制反推（真實測試影像不會走這條路徑）。

快取檔數（遠端）：

| 快取 | 訓練 | 測試 |
|---|---|---|
| `ir_pure_gray` | 1046 | 696 |
| `ir_detrend3` | 1046 | 696 |
| `ir_detrend3_agc` | 1046 | 無 |
| `ir_pure_gray_agc` | 1046 | 無 |

### 3.6 `thermal_v3` 模組特徵（`thermal_v3.py:112-274`；`stage1.thermal_v3`）

每個模組四邊形在內縮多邊形上、只取遮罩內像素計算；影像尺度 S 為遮罩內 IQR（下限 2.0）。這些是無標註的統計特徵，供 pseudo-label、分類器表格輸入、成因分類器與 Stage 5 使用。

| 特徵 | 定義 |
|---|---|
| `v3_d{99,95,90,80}_n` | `(Pxx - P50) / S`，模組相對自身中位數的升溫 |
| `v3_zknn_d*` | 與 kNN 鄰居比較的穩健 z 分數；`knn_k: 9`，鄰居少於 `knn_min_n: 3` 時為 0；MAD 下限 `max(1.0, 0.04 x S)` |
| `v3_zglob_d90`、`v3_zmax` | 全域 z；`v3_zmax = max(zknn_d99, zknn_d95)` |
| `v3_hot_excess`、`v3_zknn_hot` | 熱門檻 = 自身中位數 + 鄰居 (P99 - P50) 的中位數 + `max(2.0, 0.25 x S)`，上限 250；熱像素比例減去鄰居中位數（下限 0）；及其 kNN z |
| `v3_white_excess` | 模組內 RGB 三通道分別高於 (240, 240, 180) 的像素比例，減去 kNN 鄰居該比例的中位數（沒有鄰居時為原比例）；量自原始 IR jpg 或 AGC JPEG |
| `g3_axis_ratio`、`g3_through_long`、`g3_through_short`、`g3_n_blobs_norm` | 校正後模組座標系中的形狀特徵 |
| `u3_d99`、`u3_z95`、`u3_hot`、`u3_raw`、`v3_score` | 對無標註參考分布（`IR_gray` = 訓練原圖、`IR_pseudo` = 訓練 AGC 副本、`IR_pseudo_test` = 真實測試偽彩色模組）的 ECDF 等級；實跑未觸發 fallback，`v3_score = u3 = u3_raw` |

另保留 7 個 v1 舊欄位（`v2_zknn`、`v2_dself`、`v2_sat_frac` 等）。

### 3.7 Stage-1 驗證閘門（`diagnostics/thermal_v3_validation.md`，2026-11-22 15:38:14；總結 WARN）

| 閘門 | 等級 | 值 | 規則 | 結果 |
|---|---|---|---|---|
| v3 對 v2 top-k recall，IR_gray | AUTO | 1.000 對 0.9977 | 不差超過 0.01 | 通過 |
| v3 對 v2 top-k recall，IR_pseudo | AUTO | 0.9595 對 0.8941 | 同上 | 通過 |
| AGC 副本上的目標 | WARN | AUROC 0.988、top-k 0.9595、exact 0.9206 | AUROC >= 0.985、top-k >= 0.90 | 通過 |
| AGC 對比 | HARD | IQR 中位數 56.0（模組數 >= 28 的陣列） | [50, 65] | 通過 |
| AGC 飽和 | HARD | frac240 0.0601、frac250 0.0253 | [0.045, 0.075]、[0.012, 0.032] | 通過 |
| sigma / 短邊 | WARN | 4 個領域皆 100% 在範圍內 | 90% 在 [0.9, 1.1] | 通過 |
| ch1 振幅匹配 | HARD | 訓練 AGC 陣列 190.3 對 測試偽彩色 203.6（6.6%） | 15% 內 | 通過 |
| ch2 增益不變性 | HARD | 30.35 對 30.35 | 15% 內 | 通過 |
| ch2 內容 | WARN | 30.35 對 58.90（48.5%） | 15% 內 | **未通過** |
| ch1 head-room | WARN | 測試偽彩色 P99.9 = 203.6 | >= 200 | 通過 |
| 暖區 | WARN | 模組中位數標準差比 0.547（28.6 → 14.8） | <= 0.6 | 通過 |

AGC 校準所對照的真實測試偽彩色參考值：IQR p50 57.5、frac240 0.0595、frac250 0.0210。

Stage 1 一共被重建過六次；只有 2026-11-22 15:38 的版本（`params_hash ba4fc8b7df1c07f2`）是實跑版本，所有 IR 偵測器訓練都在其後才開始（第一個 `S2_r1_data_f0` 為 19:31）。

---

## 4 資料強化

分兩類：**離線（資料集層級）**，在建訓練集時就產生固定影像；**線上（on-the-fly）**，訓練迴圈中即時套用。

### 4.1 EO 偵測器（繼承 v1；`stage2_data.py`、v1.yaml `stage2.aug`）

離線，fold 0 的訓練集共 1308 張（其他 fold 1313-1335 張）：

| 種類 | 規則 | fold 0 張數 |
|---|---|---|
| 原圖 | 每張 fold-train 影像（輸入為 `eo_glare_norm`） | 832 |
| `__dup1` 複製 | crack 影像的 symlink 複製（`anomaly_oversample: 2`） | 196（由 1308 − 832 − 160 − 120 推得） |
| crack 模組交換貼圖 | `crack_paste_imgs: 160` | 160 |
| 合成眩光 | `glare_imgs: 120` | 120 |

模組交換（module swap，`stage2_data.py:235-302`、`328-400`）：

| 項目 | 值 |
|---|---|
| 作法 | 將一個 crack GT 模組以四邊形對四邊形的單應性變換，貼到另一張 fold-train 影像的 `solar_panel` 四邊形上；目標標註改為 crack |
| 邊對應 | 以邊長對數成本選擇；差距在 0.15 內隨機，因此會出現 180° 翻轉 |
| 形狀限制 | 長寬比在 x1.2 內、面積在 x2 內；6 次失敗後放寬為 x1.35 與 x4 |
| 光度匹配 | `out = median(目標模組) + gain·(src − median(來源影像))`，gain = clip(IQR_dst/IQR_src, 0.67, 1.5)，在 luma 上算 |
| 邊緣 | 目標四邊形內羽化 alpha，feather = clip(0.04·√area, 1, 6) px；可貼區域不足 50% 則放棄 |
| 每張貼幾個 | 1/2/3，機率 0.5/0.3/0.2（`max_swaps` 3） |
| 目標影像權重 | 已有異常 0.5；純正常群組 G05-G12 為 3.0；其餘 1.5 |
| 來源權重 | n_cause^−0.5（稀有成因較常被貼） |
| 順序 | 貼在原始 RGB 上，之後才過 `eo_glare_norm` |

合成眩光（`preproc.py:445-490`、`stage2_data.py:404-417`）：

| 項目 | 值 |
|---|---|
| 對象 | 只用在沒有 crack 的影像；G05-G12 權重 x3，再乘 (0.25 + `eo_glare_frac` 的排名) |
| 數量 | 每張 1-3 個光斑 |
| 形狀 | 60% 為團塊（a = 0.03-0.12·√mask_area）；40% 為條紋（a = 0.12-0.45·√area，b = 0.04-0.12·a） |
| 強度 | super-Gaussian 核心，p ∈ [1.6, 3]，振幅 0.75-1.0，外加 0.08-0.3 的光暈 |
| 標註 | 不變 |

線上（Ultralytics 參數，遠端 `plan_v1/checkpoints/det_eo_{seg,obb}/fold0/args.yaml`）：

| 參數 | 值 |
|---|---|
| mosaic | 1.0（最後 8 個 epoch 關閉，`close_mosaic` 8） |
| fliplr / flipud | 0.5 / 0.5 |
| scale / translate | 0.3 / 0.1 |
| hsv_h / hsv_s / hsv_v | 0 / 0.3 / 0.3 |
| degrees、shear、perspective、mixup、cutmix、copy_paste | 全為 0 |

`args.yaml` 裡的 `erasing 0.4` 與 `auto_augment randaugment` 是 Ultralytics 分類任務的預設值，對偵測無作用。

### 4.2 IR 偵測器（v2；`s2v2_data.py:178-283`、`stage2.aug`）

離線，每個 fold 的 round 1 訓練集（數字來自遠端 `train_info.json`）：

| 種類 | 規則 | fold 0 | fold 1-4 |
|---|---|---|---|
| orig | 每張 fold-train 影像 | 832 | 829-843 |
| agc_anom | 每張 hotspot 影像一個 AGC twin（`anomaly_oversample: 2`；取代 v1 的單純複製） | 371 | 304-363 |
| agc_extra | `agc_extra_imgs: 320` 張無 hotspot 影像的 AGC twin，不放回抽樣，G05-G12 權重 x3 | 320 | 320 |
| paste | `hotspot_paste_imgs: 120` 張，在反推灰階上做 v1 模組交換；每張以 `paste_agc_p: 0.5` 的機率再做 AGC | 120 | 120 |
| 合計 | | 1643 | 1587-1643 |

AGC 影像佔比：fold 0 為 0.458，其他 fold 0.429-0.452。fold 0 物件數：solar_panel 46667、hotspot 970。

AGC twin 是靜態的：每張影像每個 round 只有一個實現，不是逐樣本以機率套用（Ultralytics 在 RAM 快取下沒有影像層級的 hook）。同一張產生的灰階影像會同時渲染為 `detrend3` 與 `pure_gray` 兩種輸入；twin 沿用原圖的模組尺度（`s2v2_data.py:148-152`）。種子為 `rng([seed, round, fold, kind, idx])`，所以 round 2 的 twin 是不同的實現。

訓練用 AGC twin = `v2_preproc.agc_sim`（`v2_preproc.py:354-413`、`stage1.agc`）：

| 步驟 | 機率 / 參數 |
|---|---|
| 1. 色調曲線 `agc_gain`（`:304-352`） | 以 `twin_p_clip: 0.85` 套用；其餘 0.15 只做調色盤來回 |
| 　對比增益 | k = clip(U(45,70)/IQR, 1, 3.5)，以中位數為軸，中位數移到 U(158,180) |
| 　冷端 | 25% 分位數以下斜率 k·U(0.5,0.8) |
| 　飽和 knee | 75% 分位數以上，斜率 k2 ∈ [0.6, 3.0]，使 U(0.035,0.085) 的像素達到 `sat_level` 240 |
| 2. 上色 | ironbow 機率 0.85；否則取其他 `AUG_PALETTES` 之一（inferno、magma、plasma、hot、afmhot、gist_heat、turbo、rainbow；不含 jet） |
| 3. JPEG | 品質 U{60..95} 來回一次 |
| 4. 反推回灰階 | v1 `ir_to_gray`（測試時的相同路徑）；若退回 luma 則改以已知調色盤反推 |

Round 2 另加入測試集 pseudo-label 影像（見 5.3）：

| 種類 | 規則 | 每 fold 張數 |
|---|---|---|
| pl | `used_det` 的測試影像中 `pl_fold ≠ k` 者（cross-fit；`pl_fold = crc32(stem) % 5`） | 169-186 |
| pl_agc | 灰階 pseudo-label 影像以 `pl_gray_agc_p: 0.5` 產生 AGC twin | 60-74 |

fold 0 的 round 2 共 1878 張、hotspot 物件 995 個。pseudo-label 影像中被判為 `amb` 的模組在訓練影像上被塗黑（膨脹 1 px）且不給標註。

線上（Ultralytics 參數，`s2v2_detect.py:156-173` 的 `v2_train_args`，以 v1 `stage2_detect.train_args` 為底；遠端 `args.yaml` 確認）：

| 參數 | 值 |
|---|---|
| mosaic | 1.0（結束前關閉：round 1 seg 6 / obb 8 / obbg 6 個 epoch；round 2 為 2） |
| fliplr / flipud | 0.5 / 0.5 |
| scale / translate | 0.3 / 0.1 |
| degrees | 0 |
| hsv_h / hsv_s / hsv_v、bgr | 強制為 0（`s2v2_detect.py:171`：通道帶有熱學語意，不可做色彩擾動） |
| mixup、copy_paste | 0 |

### 4.3 IR 裁切分類器（v2；`s3v2_train.py:223-247`）

離線：每個訓練模組有 orig 與 agc 兩個 view 的裁切（`gt`/`gtagc`、`oof`/`oofagc`），agc view 取自 3.5 的決定性 AGC 副本。

線上，依序：

| 順序 | 強化 | 機率 / 幅度 |
|---|---|---|
| 1 | AGC twin 交換（把裁切換成同一模組在 agc view 的版本） | `aug.p_rt` 0.5，GT 列與候選列都適用；只在 twin 的 target 與原列相同時使用（`s3v2_train.py:76`） |
| 2 | 角點抖動 + 由 padded crop 重新校正 | GT 列 `p_gt_jitter` 0.9；候選列 `p_cand_jitter` 0.3。每個角 ±`jitter.frac` 0.04·S，整體縮放 ±`jitter.scale` 0.03；候選列兩者減半 |
| 3 | 翻轉與旋轉 | hflip 0.5、vflip 0.5、rot90（k = 1..3）0.5 |

抖動後 9 個 context 欄位會重算；`thermal_v3` 欄位不重算。IR 沒有色彩抖動、沒有眩光、沒有 mixup。

另有一項屬於正則化的輸入擾動：`tab_drop` 0.40，每個樣本以此機率把表格嵌入換成學到的 null 嵌入（見 5.4）。

### 4.4 EO 裁切分類器（繼承 v1）

| 類別 | 強化 | 機率 / 幅度 |
|---|---|---|
| 離線 | `glare` 集：3000 個 hard-negative 裁切，涵蓋 759 張影像。每張影像最多 4 個正常模組（面積 >= 300 px²，G05-G12 影像優先），在原始影像上畫合成鏡面眩光，再走完整的 glare-norm 路徑 | 固定 3000 |
| 線上 | 對正常樣本合成眩光 | `p_glare` 0.10 |
| 線上 | 前景色彩抖動（亮度、對比、飽和度） | ±0.10 |
| 線上 | 角點抖動 | GT 0.9 / 候選 0.3（同 IR） |
| 線上 | 翻轉與 rot90 | 同 IR |

v1 的 colormap 來回 `rt` 集（`p_clip` 0.5、`p_ironbow` 0.5、twin 交換 `p_rt` 0.35）是 v1 的 IR 專用，不用在 EO；v2 的 IR 以 AGC 副本集取代它。

### 4.5 VLM（v1 訓練時的雜訊；`stage4_vlm.py`）

| 雜訊 | 值 |
|---|---|
| 四邊形抖動 | 0.03 |
| 模組數雜訊 | 0.1 |
| 配對狀態翻轉 | 0.1 |
| ironbow 來回 | p = 0.3 |
| 配對 v2 特徵 lognormal 雜訊 | 0.15 |

### 4.6 成因分類器（v2 HGB）

沒有影像強化。訓練列加入 agc twin（權重 0.5）與匹配的候選框（權重 0.5），見 5.6。

---

## 5 訓練

所有神經網路模型都用 `ckpt_select: last`：最後一個 epoch 直接存成 `best.pt`，fold-val 不參與模型選擇（因此 OOF 不受 checkpoint 選擇汙染，但也放棄了較佳的中間 epoch）。

### 5.1 EO 偵測器（繼承 v1，未在 v2 重訓）

輸入為 `cache/eo_glare_norm` RGB；類別 {0: solar_panel, 1: crack}。seg 標註是 GT 多邊形，OBB 標註是 `quad_from_points(GT)`（`stage2_data.py:9-14`）。v2 透過 `inherited/v1_eo_det_oof/{oof,test}_det_raw_polys.parquet` 使用其原始輸出，只重算幾何欄位（`s2v2_candidates.py:14-17`）。

| 參數 | EO seg | EO obb |
|---|---|---|
| 權重 | yolo11x-seg.pt | yolo11x-obb.pt |
| imgsz | 1536 | 1536 |
| batch | 2 | 4 |
| epochs | 30 | 40 |
| close_mosaic | 8 | 8 |
| fold-0 訓練時間 / VRAM 峰值 | 5454 s / 19.5 GB | 5534 s / 22.8 GB |
| fold-0 最後 epoch val | mAP50-95(M) 0.949 | mAP50-95 0.986 |

共同參數（遠端 `args.yaml`、`stage2_detect.py:137-154`）：

| 參數 | 值 |
|---|---|
| optimizer | `auto`，log 中解析為 AdamW(lr=0.001667, momentum=0.9)；`lr0=0.01` 被忽略 |
| lrf / weight_decay / warmup | 0.01 / 5e-4 / 3 epochs |
| amp / cache / workers | 開 / `false` / 12 |
| seed | 2026 + fold |
| patience / max_det | 100 / 500 |
| checkpoint | 最後一個 epoch（5 個 fold 皆為 30/40） |

這些模型訓練在 v1 的 fold 上（有洩漏），其 OOF 指標偏樂觀（`stage2_v2_report.json` meta.note）。

### 5.2 IR 偵測器 round 1（v2）

三個分支（`v2.yaml stage2.branches`），皆在嚴格 v2 fold 上訓練，val 只含 fold-val 原圖：

| 參數 | seg | obb | obbg |
|---|---|---|---|
| 模型 | yolo11x-seg | yolo11x-obb | yolo11x-obb |
| 輸入 | `detrend3` | `detrend3` | `pure_gray`（反推灰階複製 3 通道） |
| imgsz | 1024 | 1024 | 1024 |
| batch | 4 | 8 | 8 |
| epochs（`schedules.reduced.r1`） | 20 | 26 | 18 |
| close_mosaic（`stage2.r1.close_mosaic`） | 6 | 8 | 6 |
| fold-0 訓練時間 / VRAM 峰值 | 2033 s / 14.0 GB | 1922 s / 19.5 GB | 1338 s / 19.5 GB |
| fold-0 最後 epoch val mAP50-95 | 0.926（mask） | 0.994 | 0.989 |

共同參數（`s2v2_detect.py:156-173`；遠端 `det_ir_detrend_r1/{seg,obb}`、`det_ir_puregray_r1/obbg` 的 `fold0/args.yaml`）：

| 參數 | 值 |
|---|---|
| 初始化 | 預訓練權重 |
| optimizer | `auto`（`lr0=0.01` 被忽略）；三個分支 fold-0 的 log 皆解析為 AdamW(lr=0.001667, momentum=0.9)（`logs/run_v2_steps/S2_r1_train_{seg,obb,obbg}_f0.log`） |
| lrf / weight_decay / warmup | 0.01 / 5e-4 / 3 epochs |
| amp / cache / workers | 開 / `ram` / 16 |
| seed | 2026 + fold |
| checkpoint | 15 個模型皆為最後一個 epoch |

fold 4 的最後 epoch val mAP50-95 明顯較低（seg mask 0.61、obb 0.81、obbg 0.74）；fold 2 只有 seg 偏低（mask 0.84，obb 0.977、obbg 0.982）。其餘 fold 為 seg 0.90-0.94、obb / obbg 0.99。原因未驗證。

### 5.3 Pseudo-label 與 IR 偵測器 round 2

**挖掘**（`s2v2_pseudo.py`；`stage2.pseudo`）：在測試 IR 影像上，由 round-1 候選挖掘。模組集合 K 是 v1 `base_set`（vote ≥ 0.5、NMS IoU 0.3、mask_frac ≥ 0.5）。模組種類依序判定，先符合者為準（`:83-120`）：

| 種類 | 條件 |
|---|---|
| `pos` | f_anom_obb ≥ 0.50 且 f_anom_seg ≥ 0.25 且 f_anom_obbg ≥ 0.35；熱度排名 ≤ max(3, ⌈0.05·n⌉)；v3_zmax ≥ 4.0；v3_d95_n ≥ 0.5。在 IR_pseudo 另需 v0 baseline 在 IoU 0.5 命中（`require_v0`） |
| `hardneg`（僅 IR_pseudo） | probeB 在 IoU 0.5 命中；最大偵測分數 ≤ 0.05；v3_zmax 與 z_d90 ≤ 1.5；hot_excess ≤ 0.02；d99_n ≤ 影像中位數；u3 < 0.95 |
| `amb` | 偵測分數 ≥ 0.25，或 u3 ≥ 0.95，或 z_d99 ≥ 4.0。訓練影像上塗黑（膨脹 1 px），不給標註 |
| `panel` | 其餘 |

影像層級（`:129-154`）：

| 狀態 | 條件 |
|---|---|
| `ready` | IoU(K 的聯集, 遮罩) ≥ 0.97；平均 vote ≥ 0.85；最小 vote ≥ 0.60；沒有 vote 在 0.25-0.60 之間而未被解釋的候選 |
| `eligible` | ready 且 amb 比例 ≤ 0.25 |
| `used_det` | 每個領域上限 160、總上限 320 |

實際挖到的（遠端 `cache/pseudo_labels_ir/summary.json`，2026-11-23）：

| | IR_gray（496 張） | IR_pseudo（200 張） |
|---|---|---|
| ready | 281（56.7%） | 78（39%） |
| eligible | 261 | 60 |
| used_det | 160 | 60 |
| pos 模組 | 8（分布在 7 張影像） | 1 |
| used_det 影像內的 pos 模組 | 8 | 0 |
| hardneg | 0 | 0 |
| amb 模組 | 1251 | 3231 |

合計 pos 9、hardneg 0。因為 60 ≥ `min_images_pseudo` 40，所以 `r2_skip` 為 false，round 2 照常執行；summary 內有警告 "n_pos 9 < min_pos_warn 10"。唯一的 IR_pseudo 正樣本不在 `used_det` 影像中，所以**偽彩色的 pseudo-label 影像完全沒有 hotspot 標註**。

**Round 2 微調**（`schedules.reduced.r2.mode: finetune`；遠端 `det_ir_selftrain_r2/*/fold0/args.yaml`、`stage2.r2.finetune`）：

| 參數 | 值 |
|---|---|
| 初始化 | 同一 fold 的 round-1 `best.pt` |
| epochs | 6（三個分支相同） |
| optimizer | AdamW，lr0 2e-4（log：momentum 0.937） |
| lrf / warmup_epochs / warmup_bias_lr | 0.1 / 1.0 / 0.0 |
| weight_decay | 5e-4 |
| close_mosaic | 2 |
| imgsz、batch、線上強化 | 同 round 1 |
| checkpoint | 最後一個 epoch |
| fold-0 訓練時間 | seg 716 s、obb 531 s、obbg 532 s |

資料 = round-1 的各種類以 round-2 種子重新產生 + `pl` + `pl_agc`（見 4.2）。因為沒有 hard negative，`hardneg_repeat: 2` 從未生效。

Round 1 對 round 2（`stage2_v2_report.json` 的 `r1_vs_r2`；報告稱 OOF 差值為上界）：

| 指標 | round 1 | round 2 |
|---|---|---|
| OOF hotspot recall@IoU50 | 0.991 | 0.993 |
| OOF 異常 AUROC（det_max） | 0.962 | 0.980 |
| 測試 IR_pseudo 每張影像的 hotspot 候選數（det ≥ 0.25） | 13.0 | 0.75 |
| 測試 IR_gray 每張影像的 hotspot 候選數（det ≥ 0.25） | 0.82 | 0.30 |

解讀：round 2 幾乎沒有新的正樣本可學，主要學到「測試模組是 panel」；候選數從 13.0 降到 0.75 是抑制，不是找到新的 hotspot。這與 7.3 的 LB 診斷一致。

### 5.4 IR 裁切分類器（v2；`s3v2_*.py`，模型類別為 v1 `CropClassifier`）

設定解析：v1 `S3_DEFAULTS` ← `v2.yaml stage3` ← `schedules.reduced.s3 = {epochs: 6, normals_per_epoch: 4000, swin_batch: 16}`（`s3v2_common.py:53-73`、`v2.yaml:357`）。10 個遠端 `checkpoints/cls_ir_v3/{arch}/fold{k}/DONE.json` 均確認：`schedule=reduced`、6 個 epoch、batch 32 / 16、`ckpt_select=last`、`selected_epoch=5`。

**裁切**（CPU，`s3v2_crops.py`）：

| 項目 | 值 |
|---|---|
| 像素來源 | 該 view 的 `detrend3` 3 通道影像；儲存的通道順序為 blob=0、rise=1、gray=2 |
| 校正 | 透視變換（bilinear、零邊界），四邊形 → S×S 核心，外加一圈周圍影像 |
| 尺寸 | `crop_size` 256、`pad_frac` 0.0625 → pad 16，儲存 288×288 uint8 |
| 候選 target | 與 hotspot GT 的 IoU ≥ `cand_pos_iou` 0.5 → 1；IoU 在 [`cand_amb_iou` 0.1, 0.5) → -1（忽略）；其餘 0 |
| twin 配對 | GT 列：`gtagc` 中相同 `(key, gt_idx)`；候選列：agc view 中 IoU 最大且 ≥ `twin_iou` 0.5 的候選 |
| 測試 target | -2；除非與 pseudo-label 模組 IoU ≥ `pl.match_iou` 0.5（pos → 1、hardneg → 0） |

裁切集（遠端 `cache/scratch/crops/*_IR.json`）：

| 集合 | view | 來源 | 列數 | 影像 | 正樣本 | amb | 有 twin |
|---|---|---|---|---|---|---|---|
| gt | orig | 訓練 GT 物件 | 26701 | 1046 | 444 | 0 | 26701 |
| gtagc | agc 副本 | 同一批 GT 物件 | 26701 | 1046 | 444 | 0 | – |
| oof | orig | OOF 候選 | 28406 | 1046 | 441 | 19 | 28064 |
| oofagc | agc | agc view 的 OOF 候選 | 28661 | 1046 | 444 | 20 | – |
| test | orig | 測試候選 | 31103 | 696 | 9（pseudo-label pos） | – | – |

**表格輸入：25 欄**（`s3v2_common.py:96-117`，有 hard assert）：

- 9 個 context 欄位（裁切統計相對於同影像中位數）：`ctx_fg_frac`、`ctx_g_mean_d`、`ctx_g_std_r`、`ctx_g_p95_d`、`ctx_dr_p95_d`、`ctx_dr_max_d`、`ctx_blob_frac_d`、`ctx_blob_max_d`、`ctx_blob_elong`（`BLOB_THR` 0.25）。
- 16 個 `thermal_v3` 欄位：`v3_d99_n/d95_n/d90_n/d80_n`、`v3_zknn_d99/d95/d90/d80`、`v3_zglob_d90`、`v3_hot_excess`、`v3_zknn_hot`、`v3_white_excess`、`g3_axis_ratio`、`g3_through_long`、`g3_through_short`、`g3_n_blobs_norm`。
- 相對 v1 移除：`ctx_rel_area`、`ctx_aspect`、絕對值類（`ctx_g_mean`、`ctx_rise_max`、`ctx_hot_frac` 等）、`low_res_flag` 與 v2_* 欄位。理由是它們是場景捷徑，無法遷移到 AGC 截斷的領域（`s3v2_common.py:18-20`）。
- 轉換：`ctx_g_std_r`、`ctx_blob_elong`、`g3_axis_ratio` 取 log；10 個 `SLOG_COLS_V3` 取 signed log1p；再以 fold-train 列擬合穩健標準化（中位數、IQR/1.349），最後 soft clip 5·tanh(z/5)。

**架構**：

| 架構 | timm 模型 | 網路輸入 | batch | 推論 batch | VRAM 峰值 | 每 fold 時間 |
|---|---|---|---|---|---|---|
| convnext | `convnext_large.fb_in22k_ft_in1k_384` | 256 | 32 | 64 | 10.93 GB | 321-352 s |
| swin | `swin_large_patch4_window12_384.ms_in22k_ft_in1k` | 384（256 的裁切 bilinear 放大，非原生 384） | 16 | 32 | 16.67 GB | 1015-1074 s |

backbone 池化特徵與表格 MLP（25→64→64，GELU）串接，再經 Dropout 0.2 → Linear → 512 → GELU。輸出頭：異常 logit、成因 logits（4 個 hotspot 聚類 `hotspot_0..3`）、僅表格的輔助 logit。`drop_path` 0.2、`dropout` 0.2。`tab_drop` 0.40（v1 為 0.15）；`p_vis` 是用 null 嵌入時的輸出（純影像分數）。

**取樣**（`s3v2_train.py:90-184`）：

| 項目 | 值 |
|---|---|
| 每 epoch 異常 | 每個異常 × `anomaly_repeat` 4 |
| 每 epoch pseudo-label 正樣本 | × 2（`round(4 × pl.pos_weight 0.5)`），只用 `pl_fold != k` 者 |
| 每 epoch 正常 | `normals_per_epoch` 4000，不放回 |
| hard negative（權重 `hardneg_weight` 3.0） | G05-G12 群組、所有 agc view 列、`f_max_anom ≥ 0.05`（`hardneg_det_conf`）的候選、pseudo-label hard negative |
| fold 0 實際 | 832 訓練 / 214 val 影像；異常 764（gt 381、oof 378、oofagc 5；757 個有 AGC twin）；正常池 47982（9899 hard）；pseudo-label 正樣本 9、hard negative 0 |
| 每 epoch 步數 | convnext 221 / swin 442（約 7074 個樣本） |
| 其他 fold 異常數 | 752 / 742 / 666 / 636；pseudo-label 正樣本 7 / 8 / 4 / 8 |
| 驗證（只供回報） | 所有 fold-val 異常 + `val_max_normals` 3000 個正常 |

**損失與最佳化**（`s3v2_train.py:380-385`）：

| 項目 | 值 |
|---|---|
| 損失 | `focal(γ=2, 無 alpha) + 0.5 × class-balanced CE（成因，β=0.999，僅異常樣本）+ 0.3 × focal（僅表格 logit）` |
| optimizer | AdamW，backbone lr 1e-4，head ×10（`head_lr_mult`），wd 0.05（norm 與 bias 不加），betas (0.9, 0.999) |
| 排程 | warmup 6% 步數，之後 cosine 降到基礎 lr 的 2% |
| 其他 | grad clip 2.0、bf16 autocast、channels_last、8 個 DataLoader worker |
| epochs | 6；最後一個 epoch 存為 `best.pt` |

**表格模型 `p_tab`**（`s3v2_infer.py:318-378`）：每個 fold 一個 `HistGradientBoostingClassifier`，輸入同樣 25 欄；`max_iter` 250、lr 0.06、`max_leaf_nodes` 31、`min_samples_leaf` 40、l2 1.0、無 early stopping；正常樣本上限 60000 並以反比例加權。

### 5.5 EO 裁切分類器（繼承 v1，未重訓）

| 項目 | 值 |
|---|---|
| 進入 v2 的方式 | 由 `inherited/v1_eo_cls_ckpts/*` 複製列；`view=orig`、`domain=EO`、`p_*_cal` = 原始機率（無 Platt）、訓練列 `oof_leaky_v1=True`（`s3v2_infer.py:624-670`） |
| v1 profile | `reduced`（v1.yaml:46）：6 epochs、每 epoch 4000 個正常、swin batch 16、TTA `[none, hflip]` |
| 裁切 | `cache/eo_glare_norm` RGB，S=384、pad 24、P=432；兩個架構皆 384 輸入 |
| 裁切集 | gt 29905（crack 352）、oof 30772（正 352）、test 43516 |
| hard negative ×3 | G05-G12、glare 列、原始眩光比例 ≥ 0.85 分位數、偵測器誤報 ≥ 0.05 |
| 表格 | 13 個 EO context 欄位 + 4 個（`eo_rel_L`、`eo_rel_L_z`、`eo_rel_contrast`、`eo_highlight_frac`）；`tab_drop` 0.15 |
| 損失 / optimizer | 與 5.4 相同 |
| 每 fold | 550-574 個異常（一半 GT、一半候選），正常池 43k-55k |
| v1 EO pooled OOF AUPRC | ensemble gt 0.9956 / cand 0.9958；convnext 0.9804 / 0.9867；swin 0.9926 / 0.9961；3 個 crack 聚類的成因準確率 1.0 |

### 5.6 成因分類器（v2，僅 IR；`s4v2_features.py`、`s4v2_clf.py`）

句庫與隱藏成因（v1，繼承）：訓練 GT 的 129 個不同敘述句（crack 49、hotspot 80）；以平台設定的 BERTScore（`bert-base-chinese, num_layers=8, lang=zh, rescale_with_baseline=True, idf=False`）算 129x129 F1 矩陣；聚類得 3 個 crack + 4 個 hotspot 成因。分裂的接受條件為 dBIC < -10（`bic_margin`）且 permutation p < 0.01（2000 次）。

| 聚類 | 句數 | 實例 | 先驗 | 群組 | 配對影像有異常的比例 |
|---|---|---|---|---|---|
| crack_0 | 26 | 310 | 0.881 | G04 | 0.994 |
| crack_1 | 18 | 34 | 0.097 | G01 | 0 |
| crack_2 | 5 | 8 | 0.023 | G07 | 0 |
| hotspot_0（面板破裂致熱） | 26 | 199 | 0.448 | G04 | 0.995 |
| hotspot_1（隱裂 / 電性） | 26 | 197 | 0.444 | G02+G01 | 0 |
| hotspot_2（旁路二極體） | 17 | 31 | 0.070 | G03 | 0 |
| hotspot_3（電池片裂紋） | 11 | 17 | 0.038 | G04 | 1.0 |

另合成 3292 個 hedge 句，保留 24 個（在 0.05 simplex 格點上曾是 MBR argmax 者）；候選池共 153 句。

分類器：

| 項目 | 值 |
|---|---|
| 進池條件（`stage4.pool`；`s4v2_features.py:156`） | max(f_anom_seg, f_anom_obb, f_anom_obbg, f_max_anom) ≥ 0.15，或 p_anom ≥ 0.03，或影像內 v3_score 排名 ≤ 3 |
| 列數（`stage4_v2_report.json`） | OOF 7335 = 444 GT × 2 view + 3192 orig 候選 + 3255 agc 候選；測試 3611（灰階 1753、偽彩色 1858） |
| 特徵 | 建 101 個、用 57 個 |
| 移除的特徵（`clf.drop_features`） | 模組數欄位（`i_n_mod`、`i_n_mod_soft`、`pair_n_mod`、`pair_mod_ratio`）、絕對尺寸（`g_log_*`、`g_rel_area`、`low_res_flag`、`ctx_rel_area`、`ctx_aspect`）、前綴 `emb_`、`s3_`、`t_`。目的是去除「模組數多 = G02 = 隱裂」的捷徑 |
| 保留的特徵 | Stage-3 機率（p_anom / p_vis / p_tab，原始與校正）、`ctx_*`、`v3_*` / `g3_*` / `u3*`、相對幾何、配對 EO 證據（`pc_crack_*`、`pair_*`） |
| 模型 | v1 `FoldModel` HGB：learning_rate 0.05、max_iter 250、max_leaf_nodes 15、min_samples_leaf 8、l2 1.0、max_features 0.5（`stage4_common.py:56`）；某成因 GT 少於 5 時退回 LR，實跑 5 個 fold 皆用 HGB |
| 訓練列權重 | GT 1；agc twin ×0.5（`twin_weight`）；匹配候選（gt_iou ≥ 0.5）×0.5（`cand_weight`）；每 fold 每 view 318-381 個 GT |
| 校正 | 每 fold cross-fit 溫度（0.99-1.39）；測試 = 5 個 fold 模型平均，T = 1.263 |
| OOF GT 表現 | orig：acc 0.982、macro-F1 0.949；agc：0.980 / 0.947 |

消融（orig acc）：

| 設定 | 特徵數 | acc |
|---|---|---|
| 實跑（none） | 57 | 0.982 |
| keep_emb | 89 | 0.951 |
| keep_count | 61 | 0.966 |
| no_pair | 48 | 0.899 |

### 5.7 VLM（Qwen2.5-VL-7B-Instruct + LoRA；v1 訓練，v2 只推論）

v1 訓練設定（`stage4_vlm.py`、`stage4_common.py:79-105`；遠端 v1 `stage4_report.json` 與 `adapter_config.json` 確認）：

| 項目 | 值 |
|---|---|
| LoRA | r=16、alpha=32、dropout 0.05；作用在語言模型的 q/k/v/o/gate/up/down proj；196 個模組、40.37 M 可訓練參數、bf16 |
| optimizer | AdamW，lr 1e-4、wd 0，5% warmup 後 cosine，grad-clip 1.0 |
| batch | 1，grad_accum 8 |
| epochs | 2 |
| 每 fold 資料 | 約 600-654 個 GT 實例（EO crack + IR hotspot）；稀有成因重複 `min(4,(n_max/n_c)^0.5)` 後約 1530-1660 個樣本；約 192-208 個 optimizer step；約 30 分鐘；VRAM 峰值 17.1 GB |
| 輸入 | 三張圖 + 繁中結構化文字：校正後模組裁切（≤ 448 px，margin 0.08，28 的倍數）；全圖（≤ 640，目標以紅框標出）；配對模態全圖（≤ 640，異常候選以黃色標出）；文字含模組數、長寬比、thermal_v2 數值、熱區幾何、配對狀態、成因代碼 A.. 及其代表句 |
| 目標 | `<code>：<GT reason>`；loss = 1.0·CE(code) + 0.5·mean CE(sentence) |
| 推論 | 對代碼 token 的 logits 做 softmax |

v2 的使用方式（`stage4.vlm.mode: reuse_v1`；`s4v2_vlm.py`）：

| 項目 | 值 |
|---|---|
| 重訓 | 無。`checkpoints/vlm_reason_v2` 只有分類器 pkl、`mbr_params.json`、`xmodal.json`、`vlm_plan.json` |
| adapter | v1 fold [0, 1]（`test_adapters`），機率平均 |
| prompt | 未修改的 v1 `prompt_text`，仍含模組數與低解析度敘述；去捷徑的 `prompt_text_v2` 存在但未使用 |
| 推論量 | 3611 個池內列中，836 列由 v1 測試快取複製（IoU ≥ 0.9，`reuse_iou`），2775 列實際推論；無捨棄 |
| 速度 | 0.46 s/列，每個 adapter 約 21 分鐘，infer_bs 4 |
| OOF VLM | v1 的 444 列 OOF，來自有洩漏的 v1 fold（`vlm_oof_leaky: true`）：acc 0.937、macro-F1 0.861 |
| S5_fill | `fill_max_rows: 1000`（未觸頂）；補了 285 列（9 個多邊形），其中 217 列取自 v1 快取、68 列實際推論（`stage4_v2_report.json` 的 `fill`）；執行時間 35 s 未驗證 |

### 5.8 成因融合、跨模態修正、MBR 選句（`s4v2_mbr.py`）

融合式（`s4v2_mbr.py:10-12`、`fuse_v2:103`）：

`log p(c) ∝ a·log p_clf + b·log p_vlm + g·log π + [e=1]·w_e1·clip(log P(e=1|c), -4, 0)`

| 項目 | 值 |
|---|---|
| 擬合 | 在 444 個 OOF GT orig 列上做最大概似（`mbr_params.json`） |
| 權重 | a=0.734、b=0.185（上限 `b_max_leaky` 0.5 未觸及）、g=0.691；僅分類器時 a_clf=0.920、g_clf=0.607 |
| 證據 e（`xmodal.level: image`） | 配對的 EO 影像有 p_anom ≥ 0.5 的候選 |
| P(e=1|c)（alpha=1） | h0 0.995、h1 0.015、h2 0.030、h3 0.947（計數 [199,199]、[2,197]、[0,31]、[17,17]） |
| 跨模態權重 | w_e1=0.5、w_e0=0（單向） |
| MBR | `argmax_y Σ_c p_c · (lam·S + (1-lam)·S_loo)[y,c]`；格點 lam {0,.25,.5,.75,1} × beta {0,.5,1}，選到 lam=0.25、beta=0、pool=all、準則 mean_f1 |
| OOF F1_TEXT | 1.0（S、sub、S_loo 皆是）；原始平均 BS 為 0.929 / 0.798 / 0.768 |

EO 的敘述句由 v1 `reason_mbr` 原樣繼承（`reason_src='v1'`）。

---

## 6 推論與決策

### 6.1 偵測器推論與 TTA

| 項目 | EO（v1） | IR（v2，`s2v2_detect.py:441-567` 的 `infer`） |
|---|---|---|
| imgsz | 1536 | 1024 |
| conf / NMS IoU / max_det | ≥ 0.01 / 0.6 / 500 | ≥ 0.01 / 0.6 / 500 |
| TTA | none + hflip | none + hflip |
| batch | 8（v1 `stage2_detect.py:85` 的預設 `infer_batch.EO`；v1 步驟 log 的指令未帶 `--infer-batch`） | 16（`stage2.infer_batch`） |
| NMS | – | multi-label；Ultralytics NMS 時限提高到 60 s/張 |
| 幾何 | – | seg：`retina_masks`，最大輪廓 → 最小面積四邊形，偏移 +0.5 px；OBB：`xyxyxyxy` |
| 每個 cluster 的來源數（測試） | 20 = 5 fold × 2 架構 × 2 TTA | 30 = 5 fold × 3 分支 × 2 TTA |
| 每個 cluster 的來源數（OOF） | 4 | 6 = 1 fold × 3 分支 × 2 TTA |

IR 推論的 view：OOF `orig`、OOF `agc`（決定性 AGC 副本，僅 round 2）、test `orig`。

### 6.2 候選融合（`s2v2_candidates.py:325-427`）

- 丟棄 conf < `min_score` 0.02 的列，再以 v1 的貪婪分群（依 conf 排序，`fuse_iou` 0.5）合併，並即時更新 conf 加權的平均四邊形 `poly_mean`。
- 特徵：各分支的 `f_anom_{seg,obb,obbg}`（每個來源的最佳異常 conf 加總 ÷ 該分支的來源數）、`f_vote`、`f_det_n`（f_anom ≥ 0.25 的分支數）。
- pseudo-label 過的測試影像，其異常特徵只取 held-out 的 `pl_fold` 模型（`heldout_map`）；影響 3627 個灰階列與 5710 個偽彩色列。

### 6.3 角點共識（`v2_corner.py:131-205`）→ `poly`

每個來源取一個代表框，權重 = conf^weight_pow × arch_w。每個角：加權中位數；MAD 尺度 τ = max(1.4826·wMAD, 0.35 px, 0.004·√area)；超過 trim_k·τ 者剔除（最多剔除 40% 權重，且 n ≥ 3 才剔）；角點 = 其餘的加權平均。結果無效或與參考框 IoU < 0.9 時退回 `poly_mean`。

| 模態 | 實際使用參數（遠端 `consensus_*.json`） | OOF mean r（共識 對 平均框） |
|---|---|---|
| EO | 預設：trim_k 2.5、weight_pow 1.0 | 0.9475 對 0.9450 |
| IR | 研究後改為 trim_k 1.5、weight_pow 2.0 | 0.9284 對 0.9244 |

兩者 `geom_src = consensus`。邊緣微調（`v2_corner.py:230-292`，產生 `poly_er`）有計算但兩個模態都不允許使用（`geom_allowed = [mean, consensus]`），因為它讓 OOF mean r 下降 0.022（EO）與 0.020（IR）。沒有訓練過任何 keypoint refiner；`corner_refiner/` 只放共識參數。

### 6.4 分類器推論（`s3v2_infer.py`）

| 項目 | 值 |
|---|---|
| TTA | `[none, hflip]`，機率取平均 |
| `p_anom` | convnext 與 swin 的 TTA 平均再平均 |
| 測試的 fold 彙整 | 5 個 fold 模型平均；但 pseudo-label 測試影像的列只由 `pl_fold(stem)` 的模型評分（9337 列：灰階 3627、偽彩色 5710） |
| 測試列數 | 31103：IR_gray 13931 列 / 496 張，IR_pseudo 17172 列 / 200 張 |
| 嵌入 | 以 4444 個錨點列（444 GT 異常 + `anchor_normals` 4000）做 generalised Procrustes 對齊各 fold 特徵空間，再 PCA-32（解釋變異 0.982） |
| 校正（`calibrate: platt`） | 對每個分數（`p_anom`、`p_vis`、`p_tab`）與每個 IR 領域擬合 `sigmoid(a·logit(p)+b)`；OOF 列 cross-fit，測試列用全部 fold |

| 領域 | 擬合集 | n | 正樣本 | `p_anom` a / b | `p_tab` a / b |
|---|---|---|---|---|---|
| IR_gray | 全部 orig 候選 | 28387 | 441 | 1.458 / -0.985 | 0.752 / -0.041 |
| IR_pseudo | 陣列影像（`n_modules ≥ 28`，`stage5.pseudo_min_modules`）的 agc 候選 | 21916 | 193 | 1.421 / -0.168 | 0.688 / +0.456 |

### 6.5 Stage 5 決策（`s5v2_decide.py`；參數取自遠端 `configs/stage5_v2_params.json`）

流程：scores → keep → dedupe → snap → labels（threshold | gate）→ rescue → recover → dilate → reasons。

三個領域分開處理：`EO`、`IR_gray`（496 張測試）、`IR_pseudo`（200 張測試；OOF 以訓練 IR 的 AGC 副本代替）。

IR 異常分數（`fuse_scores:238`）：`s_fuse = Σ w_i x_i / Σ w_i`（只計有限值的訊號）；`is_anom = s_fuse ≥ t_anom OR gate_fire`。

| 領域 | w_seg | w_obb | w_obbg | w_vis | w_cls | w_u3 | w_tab | t_anom | t_keep |
|---|---|---|---|---|---|---|---|---|---|
| IR_gray | 0.65 | 0.5 | 0.35 | 1.0 | 0.4 | 0.7 | 0.8 | 0.44 | 0.56 |
| IR_pseudo | 0.2 | 0.3 | 0.5 | 0.45 | 0.05 | 0.35 | 0.4 | 0.32（測試上經 count guard 後為 0.31） | 0.29 |

EO：v1 的 `compute_scores`，分數凍結為 v1 值（`eo.freeze_scores`）：t_anom 0.58、t_keep 0.5、w_panel_seg 0.55、w_panel_obb 0.6；只搜尋 snap / offset 相關參數。

參數搜尋：

| 項目 | 值 |
|---|---|
| 方法 | Optuna TPE，2 輪 × {EO 60、IR_gray 150、IR_pseudo 150} 次試驗，之後 refine 與 select（tol 0.003、subset p10） |
| 目標 A | 0.7·TIoU + 0.3·TEXT，在 EO + IR_gray 上 |
| 目標 B | 同式，IR 換成 IR_pseudo（訓練 IR 的 AGC 副本）；TIoU 只用模組數 ≥ 28 的影像（1046 張中的 263 張） |
| mix | (496·A + 200·B) / 696 |
| 文字分數 | `mean3` |

### 6.6 Guard 與規則

| 機制 | 定義 | 實跑結果 |
|---|---|---|
| Anti-veto gate（`compute_scores:296`） | `#{f_anom_* ≥ g_t_det} ≥ g_k AND u3 ≥ g_u` | 選到最嚴格的平手點（g_k=3、g_t_det=0.5、g_u=0.995，兩個 IR 領域相同）；目標值與關閉相同；測試上 `gate_n = 0`，等同無作用 |
| 雙條件 rescue（`rescue_static:301`） | v3_zmax ≥ r_z、v3_n_nb ≥ 3、v3_d95_n ≥ r_d95n、u3_d99 ≥ r_u、det ≥ r_det、在非異常中排名 ≤ r_rank | primary 關閉（每個領域 432 個格點皆無改善）。cliff_safe 開啟：灰階 r_z 12、r_d95n 0.75、r_u 0.98、rank 1、det 0.05；偽彩色 r_z 4、r_u 0.99、rank 2、det 0。測試 rescue：灰階 2 + 偽彩色 29 |
| Count guard（`count_guard:310`） | 限制 IR_pseudo 測試 hotspot 總數在先驗範圍內，不足則放寬 t_anom | 見下表 |
| Cliff guard（`s5v2_guard.py`） | 以 v1 probeC 的結果保底，避免灰階 IR 分數掉落 | 見下表 |
| 寫檔時限制（`s5v2_submit.py:739`） | 非 verbatim 的 hotspot 若有 xm_e，不得保留 hotspot_1 的句子 | 所有檔案觸發 0 次 |

變體門檻：

| 變體 | t_anom 灰階 | t_anom 偽彩色（搜尋值） | gate | rescue |
|---|---|---|---|---|
| primary | 0.44 | 0.32 | 開 | 關 |
| high_prec | 0.70 | 0.42 | 關 | 關 |
| cliff_safe | 0.20 | 0.26 | 開 | 開 |

Count guard：

| 變體 | 範圍 | 調整前 → 後 | 動作 |
|---|---|---|---|
| primary | [150, 700] | 143 → 150 | t_anom 0.32 → 0.31 |
| high_prec | [100, 700] | 33 → 105 | t_anom 0.42 → 0.32 |
| cliff_safe | [150, 900] | 337 → 337 | 無 |

Cliff guard 的組成：

| 規則 | 數量 | 用於 |
|---|---|---|
| `probeC_gray`：v1 probeC 的灰階 hotspot 原樣套用（座標 + 句子）；與之 IoU ≥ 0.5 的 v2 物件被移除 | 179（每個檔案 179/179；其中 88 個帶通用 hedge 句 H0） | 全部 |
| `v1_primary_pseudo`：relabel guard | 87（primary 最終檔中 32 個歸因於此） | primary、cliff_safe |
| `v2_probeC_rule`（v2_zknn ≥ 8、rank ≤ 2） | 182 | 僅 cliff_safe |
| `probeC_pseudo_supported`（det ≥ 0.15） | 219 | 僅 cliff_safe |
| 成因覆蓋 | 1 次改寫（h0 → h3） | 僅 cliff_safe |

### 6.7 提交檔（遠端與本機 `plan_v2/submissions/`；全部通過官方 `--check`）

| 檔案 | IR_gray hotspot | IR_pseudo hotspot | crack | 說明 |
|---|---|---|---|---|
| `sub_v2_primary.json` | 194（179 verbatim + 15） | 150 | 41 | v2 EO + IR |
| `sub_v2_high_prec.json` | 188 | 105 | 41 | |
| `sub_v2_cliff_safe.json` | 246 | 337 | 41 | |
| `sub_v2_L1_pseudo_only.json` | 179 | 150 | 41 | 以 probeC 為底、v1 幾何；947 個 probeC 偽彩色 hotspot 改回 panel |
| `sub_v2_L2.json` | 194 | 150 | 41 | L1 + 15 個灰階 v2 relabel |
| `sub_v2_L3.json` | 194 | 150 | 41 | v2 IR 幾何，EO 由 probeC 原樣帶入 |
| `sub_v2_H1_probeC_union.json` | 246 | 1125 | 41 | cliff_safe + 788 個（未與既有 hotspot 配對的 probeC 偽彩色 hotspot；relabel 或追加） |
| `sub_v2_H2_probeC_union_official.json` | 246 | 1475 | 41 | H1 + 350 個（來源依檔名為官方 baseline；來源未逐一驗證） |
| `sub_v2_H3_v2rank_1000.json` | 246 | 1000 | 41 | cliff_safe + 663 個排名最高者 |

- H1-H3 由 `src/probes/build_hybrid.py` 在流程外事後產生，以 cliff_safe 為底，只改 200 張偽彩色測試影像（IoU 0.5 配對 / relabel panel / 追加）。H3 的排名分數為 0.5·max(f_anom_seg, f_anom_obb, f_anom_obbg, f_max_anom) + 0.25·p_vis_cal + 0.25·u3，N=1000（`build_hybrid.py:13、53、183`）。新增 hotspot 的句子是否全部為 hotspot_1：未驗證。上表 H1-H3 的 hotspot 數已由遠端提交檔重新計數確認。
- H1-H3 已建立、尚未上傳、沒有分數，也沒有 OOF 估計。
- 上傳規則：L1 → L2 → L3 → primary，一次一個；沒有任何自動上傳。
- v1 參考數量（灰階 / 偽彩色）：v1 primary 40 / 87；probeC 179 / 1091。
- 測試句子幾乎退化為單一成因：3611 個池內列的 argmax 為 h1 3402、h0 152、h2 57，共 8 個不同句子；primary 的 165 個非 verbatim hotspot 中 161 個是 hotspot_1。

---

## 7 結果

### 7.1 OOF（`diagnostics/v2_full_report.md`）

| 變體 | A | B | B_all | mix | F1 hotspot（A / B） |
|---|---|---|---|---|---|
| primary | 0.9754 | 0.9675 | 0.9673 | 0.9731 | 0.9599 / 0.9286 |
| high_prec | 0.9639 | 0.9604 | 0.9655 | 0.9629 | 0.9112 / 0.8984 |
| cliff_safe | 0.9634 | 0.9565 | 0.9522 | 0.9614 | 0.9091 / 0.8817 |

primary 的 A：TIoU 0.9649、TEXT 1.0、F1 panel 0.9481、F1 crack 0.9866；subset p10 mix 0.9677。

IR_pseudo 消融（目標 B 的變化）：detector_only −0.022、no_u3 −0.007、snap_off −0.005、classifier_only −0.002、rescue_on −0.004。

**這些 OOF 數字偏樂觀，不能當作 LB 的預估，原因：**

1. EO 部分來自 v1 的 fold（38/166 個 segment 被切開），EO 偵測器、EO 分類器、VLM OOF 都有洩漏。
2. 目標 B 的「IR_pseudo」是訓練影像的 AGC 模擬副本，不是真實偽彩色影像。Stage-1 的 ch2 內容閘門未通過（30.4 對 58.9），代表模擬與真實有差距。
3. Round 2 有間接洩漏：round-1 的測試候選融合了全部 5 個 fold 模型，pseudo-label 因而帶有看過 fold-k val GT 的模型資訊（`v2_full_report.md:1009`）。
4. 嚴格 fold 只保證 0/166 個 segment 被切開；D < 0.12 的影像對仍有 31.3% 跨 fold。
5. Stage 5 參數是在同一批 OOF 上搜尋的。

IR 分類器 OOF（AUPRC，`diagnostics/stage3_v2_ablation.json`）：

| view（領域），列 | n / 正 | p_anom | p_vis | p_tab | p_anom_cal | convnext | swin | v3_score | v2_zknn |
|---|---|---|---|---|---|---|---|---|---|
| orig（IR_gray）GT | 26701 / 444 | 0.9965 | 0.9959 | 0.9857 | 0.9938 | 0.9923 | 0.9971 | 0.677 | 0.517 |
| orig 候選 | 28387 / 441 | 0.9966 | 0.9957 | 0.9852 | 0.9942 | 0.9921 | 0.9971 | 0.663 | 0.481 |
| orig 候選，陣列 | 21692 / 190 | 0.9989 | 0.9976 | 0.9888 | 0.9989 | 0.9984 | 0.9984 | 0.751 | 0.440 |
| agc（IR_pseudo）GT | 26701 / 444 | 0.9955 | 0.9952 | 0.9590 | 0.9939 | 0.9950 | 0.9925 | 0.752 | 0.175 |
| agc 候選 | 28641 / 444 | 0.9941 | 0.9929 | 0.9583 | 0.9926 | 0.9918 | 0.9935 | 0.761 | 0.158 |
| agc 候選，陣列 | 21916 / 193 | 0.9913 | 0.9870 | 0.9480 | 0.9883 | 0.9863 | 0.9894 | 0.785 | 0.184 |

- 依 fold（候選 `p_anom`）：orig 1.000 / 0.9998 / 1.000 / 1.000 / 0.9866；agc 1.000 / 0.9994 / 0.9974 / 1.000 / 0.9803。
- 依群組：G01（7 個正樣本）0.53 orig / 0.54 agc；G02-G04 ≥ 0.99。
- orig 候選最佳 F1：0.990（門檻 0.604）。
- 無標註的測試代理：`f_anom_obb ≥ 0.5` 的測試候選，其 `p_anom` 中位數在 IR_gray 為 0.967（n=56），在 IR_pseudo 只有 0.344（n=59；校正後 0.253，`p_tab` 0.0006）。v1 在 IR_pseudo 的對應值為 0.02。
- `p_anom ≥ 0.5` 的測試列比例：灰階 0.67%、偽彩色 0.51%。

各分支 round 2 的 OOF hotspot recall / 誤報數（conf ≥ 0.25，444 個 GT；由監控 agent 事後計算，不是流程輸出）：

| view | seg | obb（detrend3） | obbg（pure gray） |
|---|---|---|---|
| 原圖 | 0.894 / 42 | 0.894 / 26 | 0.867 / 22 |
| AGC | 0.887 / 73 | 0.908 / 43 | 0.887 / 52 |

### 7.2 Public Leaderboard

| submission | pseudo-colour IR hotspots | TIoU_hotspot | TIoU_crack | TIoU_solar_panel | F1_TEXT | total |
|---|---|---|---|---|---|---|
| v1 probeC (best so far) | 1091 | 0.344 | 0.872 | 0.931 | 0.966 | 0.7906 |
| v2 cliff_safe | 337 | 0.27345 | 0.87177 | 0.93155 | 1.0 | 0.7846 |
| v2 primary | 150 | 0.15737 | 0.87177 | 0.93112 | 1.0 | 0.7574 |

### 7.3 診斷

- v2 的偽彩色 hotspot 幾乎是 probeC 的子集：IoU ≥ 0.5 下 cliff_safe 為 303/337、primary 為 144/150。
- 框越少分數越低（1091 → 337 → 150 對應 TIoU_hotspot 0.344 → 0.273 → 0.157），也就是目前受限於 recall，不是 precision。
- v2 的 IR 偵測器在真實偽彩色測試影像上極度保守：17172 個候選模組中只有 117 個 `f_anom_obb ≥ 0.25`，seg 為 0。
- `PLAN.md` 的前提是「probeC 那 1091 個暖區框多數是誤報」，LB 結果與此相反。
- 自我訓練幾乎沒有發生：只有 9 個 pseudo-label 正樣本、0 個 hard negative；round 2 反而把偽彩色候選數從每張 13.0 壓到 0.75。
- OOF（primary mix 0.9731、IR_pseudo F1 hotspot 0.9286）與 LB（TIoU_hotspot 0.157）的落差，說明 AGC 模擬副本不足以代表真實偽彩色測試影像。
- v2 的改善在文字：F1_TEXT 由 0.966 到 1.0。TIoU_crack 與 TIoU_solar_panel 基本不變（EO 為繼承）。
- H1 / H2 / H3（偽彩色 hotspot 1125 / 1475 / 1000）是針對 recall 不足所建的混合檔，尚未上傳、沒有分數。

---

## 8 已知問題與與 PLAN.md 的差異

### 8.1 與 PLAN.md 的差異

| 項目 | PLAN.md | 實際 |
|---|---|---|
| 排程 | round 1 為 35/50/50 epochs；round 2 從頭訓練；分類器 8 epochs、6000 個正常、swin batch 24；VLM 在嚴格 fold 上重訓 | `reduced`：20/26/18；round 2 為 6 epoch 微調；分類器 6 epochs、4000、batch 16；VLM 重用 v1（5 個 fold 中的 2 個） |
| IR ch0 | P10-P98 分位數對齊 | `ch0_mode: raw`，未更動的灰階 |
| ch1 背景核 | 1.5-2 個模組寬 | 1 個模組寬（`sigma_mult: 1.0`）；contract D16 稱 PLAN 的核會把暖區留下（比值 0.82-0.92） |
| 尺度估計 | 由遮罩連通元件 | 由繼承的 v1 IR 候選（來自有洩漏的 v1 fold），遮罩法只在 2 張測試影像作為 fallback |
| AGC 強化 | 每個樣本 50% 機率 | 靜態 twin 集（佔 43-46% 影像，每張每 round 一個實現） |
| `ir_pure_gray` | 新的反推 | v1 `ir_gray` 複製 3 通道 |
| ready 門檻 | 遮罩 IoU 0.98 | 0.97；即使如此偽彩色只有 39% ready，使用 60 張（上限 160） |
| 角點精修 | 訓練 keypoint refiner | 沒有訓練；只有共識參數；邊緣微調因變差而停用 |
| 飽和比例 | "5.95% at >= 245" | 該數字其實是 >= 240；>= 245 為 4.10%（contract D2）。AGC 模擬依 >= 240 與 IQR 校準 |
| VLM prompt | 去捷徑版本 | 仍用含模組數與低解析度敘述的 v1 prompt；`prompt_text_v2` 未使用 |

### 8.2 沒有照預期運作的部分

- **自我訓練幾乎沒有正樣本**：pos 9、hardneg 0；probeB hard-negative 路徑與 `hardneg_repeat: 2` 從未生效。8 個灰階正樣本全部沒有 v0 命中（`n_pos_v0` 0）；IR_pseudo 要求 v0 使候選由 2 個變 1 個。
- **真實偽彩色的落差仍在**：AGC 副本 OOF 接近完美（0.994），但真實偽彩色測試偵測的 `p_anom` 中位數只有 0.34、`p_tab` 約為 0；表格分支無法遷移。
- **primary 的偽彩色數量落在 count guard 下限**：150 是先驗範圍決定的（調整前 143），不是校正門檻決定的；high_prec 同理由 33 放寬到 105。
- **Anti-veto gate 無作用**；**rescue 在 primary 被否決**，只在 cliff_safe 啟用。
- **ch2 內容閘門未通過（WARN）**：模擬的訓練陣列團塊振幅約為真實測試偽彩色的一半（30.4 對 58.9），ch2 留有領域落差。
- **暖區根因只有部分證據支持**：v1 OBB 命中的模組位於影像內亮度的第 46 百分位（`obb_hit_pct` 46.2，1090 個模組），並不比鄰居熱。
- **v3 並非全面優於 v2**：灰階原圖上 `v3_score` exact 0.977 對 `v2_score` 0.993；AGC 副本上 top-k 0.9595 對 0.9685。AUTO 閘門比的是 `u_v2`（0.894）而非 `v2_score`，因此通過。
- **fold 平衡變差**：fold 3、4 的 hotspot 為 112、126（fold 0-2 為 63-74）；G02 不在 fold 2；fold 1 只有 2 個 crack segment。fold 4 是最弱的 fold。
- **IR 角點共識證據薄弱**：OOF 增益 +0.004，但無標註測試代理為 −0.0004（警告 `geom_direction_mismatch`），代理 corner_px 也比平均框差（2.41 對 2.24）。參數在 6 來源的 OOF cluster 上調，卻套用到 30 來源的測試 cluster。
- **`ckpt_select: last` 的代價**：例如 fold-0 obbg round 1 最後 epoch 0.989 低於最佳 0.994；分類器 10 個模型中有 6 個最佳 epoch 不是最後一個。
- **Platt 校正略降 pooled AUPRC**：orig 候選 0.9966 → 0.9942、agc 0.9941 → 0.9926。
- **成因融合降低 OOF 成因準確率**：僅分類器 0.982（macro-F1 0.949）；融合後 0.966（0.910）；加影像層級跨模態項後 0.962（0.900）。因 F1_TEXT 仍為 1.0，流程保留了融合。VLM OOF 有洩漏，融合權重 b=0.185 是在偏樂觀的 VLM 機率上擬合的。
- **測試句子近乎退化**：模組數 ≥ 28 的測試列，VLM 單獨有 95.9% 判 hotspot_1（分類器 82.8%、融合 96.5%）。
- **灰階 IR 依賴 v1**：primary 的 194 個灰階 hotspot 中 179 個是 probeC verbatim，其中 88 個是通用 hedge 句 H0。
- **G01 很弱**：分類器 AUPRC 約 0.53（7 個正樣本）。
- **EO 完全是 v1**：前處理、偵測器、分類器、敘述句都未重做，且訓練在有洩漏的 v1 fold 上；EO 列未校正，`thermal_v3` 欄位為 0.0。
- **AGC 副本的 workaround**：1046 張中 14 張在 JPEG 後超過 `palette_max_err`，改由已知調色盤反推。
- **驗收檢查 2 為 WARN**：test_017 在所有檔案中都沒有 hotspot。
- **混合檔 H1-H3 在流程之外**，沒有 OOF 估計。

### 8.3 未驗證項目

- fold 2 / fold 4 偵測器 val mAP 偏低的原因。
- round 2 paste 影像的確切 hotspot 數。
- 各裁切集的 `tv_mode` 分布；EO `p_tab` 的 AUPRC。
- S5_fill 的執行時間（35 s）；H1-H3 新增 hotspot 的句子是否全為 hotspot_1、H2 新增框的來源。
- 偽彩色測試影像的模組數範圍（28-112、中位數 91）僅見於 contract D5 與 `v2.yaml:326` 註解。
- 隊友的 ch0 實驗數字（P1-P99 拉伸 −0.10、CLAHE −0.17）未在本流程重現。
- VLM 訓練雜訊中「lognormal」以外的實作細節、prompt 文字欄位的完整清單（5.7）只核對了設定值與 docstring，未逐行驗證。

---

## 9 如何重現

所有訓練與推論都在訓練機上執行，本機只作為程式碼來源。

### 9.1 同步程式碼（本機 → 訓練機）

```bash
rsync -a /home/joe/桌面/aicup/plan_v2/src/     biglaptop:aicup/plan_v2/src/
rsync -a /home/joe/桌面/aicup/plan_v2/configs/ biglaptop:aicup/plan_v2/configs/
```

不要加 `--delete`。`plan_v1` 為唯讀，流程不會寫入（`PYTHONDONTWRITEBYTECODE=1`）。上列 v2 的 rsync 路徑依 v1 的慣例類推，實際當時使用的指令未驗證。

### 9.2 執行（在 biglaptop 上）

| 目的 | 指令 |
|---|---|
| 看計畫、完成狀態與 ETA，不執行 | `cd ~/aicup/plan_v2 && bash src/run_v2.sh --dry-run` |
| 只跑 Stage 0 + 1（CPU），先看 Stage-1 閘門 | `bash src/run_v2.sh --to 1` |
| Smoke 測試（輸出到 `~/aicup/plan_v2_smoke`，需主目錄已有 `STAGE_0.DONE`、`STAGE_1.DONE`） | `bash src/run_v2.sh --smoke` |
| 完整執行（預設 `reduced`，本次實跑的設定） | `cd ~/aicup/plan_v2 && nohup bash src/run_v2.sh > /dev/null 2>&1 &` |
| 依 PLAN 的完整排程（估計約 48 h，未實跑） | `bash src/run_v2.sh --schedule full` |
| 從某階段開始 / 只跑某階段 / 跑到某階段 | `--from 3` / `--only 2` / `--to 4`（S ∈ {0,1,2,3,4,5,V}） |
| 重跑某階段 | `bash src/run_v2.sh --only S --force`（`--force` 必須搭配 `--only`） |
| 只跑部分 fold | `--folds 0,1`（完整模式下只跑 per-fold 步驟，遇到彙整步驟即停） |

注意事項：

- 每個步驟成功後寫 `logs/run_v2/<step>.DONE`，重跑時自動略過，因此中斷後直接重下同一指令即可續跑。Stage 2-5 的訓練不會被隱含地重新觸發；要重算須手動刪除對應輸出。
- GPU 步驟預設逐步取得 `/tmp/aicup_gpu.lock`；`--no-gpu-lock` 可關閉。CPU 步驟以 `CUDA_VISIBLE_DEVICES=""` 執行。
- `--smoke` 拒絕寫入 `plan_v2`，也拒絕 `--schedule full`。Smoke 的預算為 round 1 8 epochs、round 2 2 epochs、分類器 1 epoch（`v2.yaml` smoke 區段）。
- 失敗步驟預設重試 2 次（`run.retries`）；exit code 2（用法錯誤）、3（Stage-1 HARD 閘門）、130 / 143（中斷）不重試。
- 不要對 `logs/run_v2.log` 再加 `| tee`，腳本自己會寫。

### 9.3 輸出位置（`biglaptop:~/aicup/plan_v2/`）

| 路徑 | 內容 |
|---|---|
| `logs/run_v2.log`、`logs/run_v2_steps/<step>.log`、`logs/timing.jsonl`、`logs/ETA.txt`、`logs/STAGE_N.DONE` | 流程紀錄、各步驟完整輸出、計時、階段完成旗標 |
| `splits/folds_v2_strict.json` | 嚴格 fold |
| `cache/ir_detrend3*`、`cache/ir_pure_gray*`、`cache/ir_agc/`、`cache/ir_detrend_info.parquet` | IR 前處理快取 |
| `cache/pseudo_labels_ir/summary.json` | pseudo-label 挖掘結果 |
| `checkpoints/det_ir_detrend_r1/`、`det_ir_puregray_r1/`、`det_ir_selftrain_r2/` | IR 偵測器（每 fold 有 `args.yaml`、`train_info.json`） |
| `checkpoints/cls_ir_v3/{convnext,swin}/fold{k}/` | IR 分類器（`DONE.json`） |
| `checkpoints/corner_refiner/consensus_{EO,IR}.json` | 角點共識參數 |
| `checkpoints/vlm_reason_v2/` | 成因分類器、`mbr_params.json`、`xmodal.json`、`vlm_plan.json` |
| `oof/`、`test_preds/` | OOF 與測試預測表（含 `crop_cls_probs.parquet`） |
| `configs/stage5_v2_params.json` | Stage 5 搜尋出的決策參數 |
| `diagnostics/` | `v2_full_report.md`、`thermal_v3_validation.md`、`folds_v2_audit.json`、`stage{2,3,4}_v2_report.json`、`stage3_v2_ablation.json`、`stage5_v2_search.json`、`run_v2_check.json` |
| `submissions/sub_v2_*.json`、`SHA256SUMS.txt` | 提交檔 |
| `inherited/` | 指向 `plan_v1` 產物的 symlink |

混合檔 H1-H3 不由 `run_v2.sh` 產生，而是由 `src/probes/build_hybrid.py` 事後建立（參數為 `--steps`，預設 `plan`，另有 `fill` / `write` 步驟，以及 `--dry`；當時實際下的指令未驗證）。提交檔與診斷檔已同步回本機 `/home/joe/桌面/aicup/plan_v2/{submissions,diagnostics}/`。
