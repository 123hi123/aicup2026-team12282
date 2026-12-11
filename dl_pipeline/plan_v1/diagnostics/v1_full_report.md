# plan_v1 完整診斷報告（Stage 5：聯合校準、提交與檢討）

> 產生時間 2026-11-18 19:02:29｜OOF folds [0, 1, 2, 3, 4]｜OOF 影像 2092 張｜文字評分變體（搜尋目標）`mean3`｜搜尋引擎 `optuna-tpe`
>
> F1_TEXT 評分設定（與 Stage 4 相同）：`exact`=S（隱藏參考句=訓練句）、`robust`=S_loo（去掉最近參考句）、`sub`=每群隨機半數成員為參考（20 次抽樣，frac 0.5，seed 2026）、`blend`=λ·S+(1−λ)·S_loo（λ=0.0，來源：stage 4 (/home/joe/aicup/plan_v1/checkpoints/vlm_reason/mbr_params.json)）、`mean3`=exact/sub/robust 三者 F1_TEXT 平均（Stage 4 準則 `mean_f1`）。決策函數內的 MBR 選句使用 Stage 4 的 λ=0.0、成因權重=無。
>
> 評分：PLAN.md 寫以 `work/score.py` 搜尋；實作改用 `fastscore`（與平台相同之 shapely 精確語意，逐圖充分統計可快取），因 `work/score.py` 在合併框上會略為高估 precision。最終參數另以 fastscore + reasonbank 獨立重算驗證（差 ≤ 1e-9）。

## 0. 摘要

| 變體 | OOF 總分 | F1_TIoU | F1_TEXT(mean3) | TEXT exact | TEXT sub | TEXT robust | TEXT blend | F1 panel / hotspot / crack | 50% 子集平均 | 子集 p10 | t_anom |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | 0.9682 | 0.9546 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 0.9682 | 0.9665 | EO 0.58 / IR 0.68 |
| conservative | 0.9543 | 0.9346 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9381 / 0.8928 / 0.9730 | 0.9541 | 0.9506 | EO 0.92 / IR 0.96 |
| cliff_safe | 0.9668 | 0.9525 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9385 / 0.9332 / 0.9859 | 0.9671 | 0.9648 | EO 0.5 / IR 0.28 |

- 官方 Baseline 訓練集稽核（**in-sample、樂觀**：其偵測器在 train 上訓練）：F1_TIoU 0.8817（panel 0.9291、hotspot 0.8323、crack 0.8836）；LB baseline 0.6523。V1 的數字是 **OOF**（每張圖由沒看過它的 fold 模型預測）。
- `sub_v1_primary.json`：64043 物件 {'solar_panel': 63875, 'crack': 41, 'hotspot': 127}，`make_submission.py --check` 通過，sha256 `6448bddee0c04701…`
- `sub_v1_conservative.json`：64043 物件 {'solar_panel': 63988, 'crack': 14, 'hotspot': 41}，`make_submission.py --check` 通過，sha256 `26538d744cc9ecc0…`
- `sub_v1_cliff_safe.json`：64043 物件 {'solar_panel': 63521, 'crack': 55, 'hotspot': 467}，`make_submission.py --check` 通過，sha256 `d4ab663ccf1c2b29…`
- 推薦上傳順序：`sub_v1_primary.json`（均衡）→ 視 LB 回饋改送 `conservative`（異常高精確率）或 `cliff_safe`（t_anom 往下 + v2 救援，提高稀有成因群的**配對**數以降低 F1_TEXT 歸零風險；成因句改寫只在不降低 OOF 總分與子集 p10 時保留，改寫本身無法產生配對，不構成歸零保證）。
- 「OOF 總分」是在同一批 OOF 影像上搜尋/選參後的值（tuned-on-OOF，偏樂觀）；學習式分數、Stage 4 融合與溫度校準已改為依 fold 交叉擬合，Stage 2/3 的 OOF 權重取固定排程的最後一個 epoch（fold-val 不參與選模）。

## 1. OOF 分數拆解（primary）

### 1.1 各類別

| 類別 | R | P | F1 | n_gt | n_pred |
|---|---|---|---|---|---|
| solar_panel | 0.9331 | 0.9440 | 0.9385 | 55810 | 55514 |
| hotspot | 0.9304 | 0.9486 | 0.9394 | 444 | 439 |
| crack | 0.9906 | 0.9813 | 0.9859 | 352 | 356 |

### 1.2 各模態 / 各 fold

| 切片 | 總分 | F1_TIoU | F1_TEXT | F1 panel / hotspot / crack | 影像數 | F1_TEXT 備註 |
|---|---|---|---|---|---|---|
| EO | 0.9760 | 0.9657 | 1.0000 | 0.9455 / – / 0.9859 | 1046 |  |
| IR | 0.9541 | 0.9351 | 0.9986 | 0.9307 / 0.9394 / – | 1046 |  |
| fold0 | 0.9789 | 0.9699 | 0.9999 | 0.9661 / 0.9667 / 0.9769 | 428 |  |
| fold1 | 0.9773 | 0.9675 | 1.0000 | 0.9535 / 0.9640 / 0.9851 | 408 |  |
| fold2 | 0.9453 | 0.9220 | 0.9998 | 0.8899 / 0.8828 / 0.9934 | 416 |  |
| fold3 | 0.9796 | 0.9710 | 0.9998 | 0.9615 / 0.9659 / 0.9855 | 416 |  |
| fold4 | 0.9779 | 0.9684 | 1.0000 | 0.9679 / 0.9486 / 0.9887 | 424 |  |

> 單一模態的 F1_TIoU 只平均該模態出現的類別；F1_TEXT 在單一模態/單一 fold 內只計該切片出現的成因群（缺群即歸零）。

### 1.3 各 group（V1 OOF vs 官方 baseline in-sample）

| group | 影像數 | V1 F1_TIoU | baseline F1_TIoU (in-sample) | V1 F1 panel / hotspot / crack | V1 n_pred panel / hotspot / crack |
|---|---|---|---|---|---|
| G01 | 576 | 0.9054 | 0.5970 | 0.9700 / 0.8061 / 0.9399 | 4405 / 10 / 37 |
| G02 | 394 | 0.9178 | 0.9206 | 0.9247 / 0.9109 / – | 33685 / 182 / 0 |
| G03 | 46 | 0.9480 | 0.8225 | 0.9564 / 0.9395 / – | 1095 / 30 / 0 |
| G04 | 610 | 0.9821 | 0.8853 | 0.9834 / 0.9713 / 0.9916 | 4420 / 216 / 311 |
| G05 | 22 | 0.9643 | 0.4709 | 0.9643 / – / – | 708 / 0 / 0 |
| G06 | 8 | 0.9595 | 0.9350 | 0.9595 / – / – | 805 / 0 / 0 |
| G07 | 116 | 0.9745 | 0.6093 | 0.9787 / – / 0.9702 | 567 / 0 / 8 |
| G08 | 14 | 0.9505 | 0.9427 | 0.9505 / – / – | 1066 / 0 / 0 |
| G09 | 36 | 0.9282 | 0.4598 | 0.9282 / – / – | 3180 / 0 / 0 |
| G10 | 144 | 0.9630 | 0.4440 | 0.9630 / – / – | 1048 / 0 / 0 |
| G11 | 80 | 0.9627 | 0.4389 | 0.9627 / – / – | 1503 / 0 / 0 |
| G12 | 46 | 0.4709 | 0.4612 | 0.9419 / 0.0000 / – | 3032 / 1 / 0 |

### 1.4 各隱藏成因群（F1_TEXT 懸崖檢查）

| 成因群 | GT 數 | 配對成功(IoU≥0.5) | 配對率 | 平均 s (mean3) | 平均 s (robust) |
|---|---|---|---|---|---|
| crack_0 | 310 | 310 | 100.0% | 0.8895 | 0.8127 |
| crack_1 | 34 | 34 | 100.0% | 0.8726 | 0.7597 |
| crack_2 | 8 | 8 | 100.0% | 0.7654 | 0.7374 |
| hotspot_0 | 199 | 198 | 99.5% | 0.7963 | 0.7947 |
| hotspot_1 | 197 | 188 | 95.4% | 0.8140 | 0.7927 |
| hotspot_2 | 31 | 30 | 96.8% | 0.8457 | 0.7660 |
| hotspot_3 | 17 | 17 | 100.0% | 0.8075 | 0.7646 |

raw（調和平均）= 0.8185；robust raw = 0.7747。`exact` 假設隱藏參考句 = 訓練句（自身也在參考內，偏樂觀）；`robust` 排除自身（偏悲觀）。

### 1.5 Public / Private 穩健度（20 個隨機 50% 影像子集）

| 變體 | 平均 | p10 | 最小 | 標準差 |
|---|---|---|---|---|
| primary | 0.9682 | 0.9665 | 0.9655 | 0.0014 |
| conservative | 0.9541 | 0.9506 | 0.9501 | 0.0027 |
| cliff_safe | 0.9671 | 0.9648 | 0.9638 | 0.0018 |

- `conservative`：t_anom 往上、在可行集內取異常 precision 最高；可行 = 懸崖守門通過、OOF 總分 ≥ primary×(1−0.02)、且 50% 子集 p10 ≥ primary p10×(1−0.02)（primary p10 = 0.9665）。選中 EO 0.92 / IR 0.96（總分 0.9543、子集 p10 0.9506、最小成因配對率 0.750）；因子集不穩被拒 0 組；v2 救援：u_zknn≥0.98、u_dself≥0.98、圖內排名≤1、融合機率≥0.25。
- `cliff_safe`：t_anom 往下、在可行集內取最小成因配對率最高；可行 = 懸崖守門通過、OOF 總分 ≥ primary×(1−0.02)、且 50% 子集 p10 ≥ primary p10×(1−0.02)（primary p10 = 0.9665）。選中 EO 0.5 / IR 0.28（總分 0.9668、子集 p10 0.9648、最小成因配對率 0.968）；因子集不穩被拒 0 組；v2 救援：u_zknn≥0.98、u_dself≥0.99、圖內排名≤1、融合機率≥0.25。

選參規則：在最佳 OOF 總分 −0.003 以內、通過懸崖守門的前 12 組參數中取子集 p10 最高者（選中第 0 名）。

## 2. 各步驟貢獻（消融，固定其他參數不重調）

| id | 說明 | 總分 | Δ | F1_TIoU | F1_TEXT | TEXT robust | F1 p/h/c | n_pred p/h/c | 子集 p10 | 懸崖守門 |
|---|---|---|---|---|---|---|---|---|---|---|
| full | primary parameters (all steps on) | 0.9682 | +0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.9665 | ✓ |
| a_max_scores | a) raw max-confidence scores (no weighted/learned combo) | 0.9525 | -0.0158 | 0.9321 | 1.0000 | 1.0000 | 0.9377 / 0.9365 / 0.9222 | 55472 / 440 / 405 | 0.9499 | ✓ |
| a_equal_anom_fusion | a) equal-weight anomaly fusion (seg / obb / ConvNeXt / Swin = 0.25 each; detector-only: seg / obb = 0.5) | 0.9672 | -0.0010 | 0.9532 | 1.0000 | 1.0000 | 0.9385 / 0.9353 / 0.9859 | 55522 / 432 / 354 | 0.9654 | ✓ |
| a_learned_scores | a) learned (logistic) scores instead of weighted | 0.9578 | -0.0105 | 0.9396 | 1.0000 | 1.0000 | 0.9370 / 0.9126 / 0.9694 | 55435 / 412 / 364 | 0.9544 | ✓ |
| a_detector_only | a) detector-only anomaly score (no Stage-3 crop classifier) | 0.9592 | -0.0090 | 0.9417 | 1.0000 | 1.0000 | 0.9382 / 0.9011 / 0.9859 | 55554 / 400 / 356 | 0.9577 | ✓ |
| a_stage3_only | a) Stage-3 p_anom only as anomaly score | 0.9643 | -0.0039 | 0.9490 | 1.0000 | 1.0000 | 0.9384 / 0.9352 / 0.9735 | 55502 / 443 / 363 | 0.9613 | ✓ |
| b_keep_off | b) no score threshold (every Stage-2 candidate kept) | 0.9681 | -0.0001 | 0.9544 | 1.0000 | 1.0000 | 0.9379 / 0.9394 / 0.9859 | 55592 / 439 / 356 | 0.9664 | ✓ |
| b_mask_filter_off | b) black-background (mask_frac) filter off | 0.9682 | -0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9384 / 0.9394 / 0.9859 | 55528 / 439 / 356 | 0.9665 | ✓ |
| c_nms_off | c) polygon NMS + containment off | 0.9682 | -0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55529 / 439 / 356 | 0.9665 | ✓ |
| c_union_off | c) union-cover suppression off | 0.9680 | -0.0003 | 0.9542 | 1.0000 | 1.0000 | 0.9383 / 0.9384 / 0.9859 | 55530 / 440 / 356 | 0.9660 | ✓ |
| c_dedup_off | c) all duplicate suppression off | 0.9675 | -0.0007 | 0.9536 | 1.0000 | 1.0000 | 0.9365 / 0.9384 / 0.9859 | 55816 / 440 / 356 | 0.9656 | ✓ |
| d_snap_off | d) mask snapping off | 0.9664 | -0.0019 | 0.9520 | 1.0000 | 1.0000 | 0.9384 / 0.9394 / 0.9781 | 55514 / 439 / 356 | 0.9647 | ✓ |
| e_recover_off | e) uncovered-foreground recovery off | 0.9682 | -0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55509 / 439 / 356 | 0.9665 | ✓ |
| e_split_toggle | e) recovery strip-splitting toggled | 0.9682 | -0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55513 / 439 / 356 | 0.9665 | ✓ |
| f_dilate_off | f) outward dilation off | 0.9680 | -0.0002 | 0.9543 | 1.0000 | 1.0000 | 0.9380 / 0.9394 / 0.9855 | 55514 / 439 / 356 | 0.9663 | ✓ |
| g_mutex_off | g) mutual exclusion off (anomalies also emitted as solar_panel) | 0.9667 | -0.0015 | 0.9525 | 1.0000 | 1.0000 | 0.9321 / 0.9394 / 0.9859 | 56309 / 439 / 356 | 0.9650 | ✓ |
| clip_off | output clipping to the image frame off | 0.9680 | -0.0002 | 0.9543 | 1.0000 | 1.0000 | 0.9382 / 0.9387 / 0.9859 | 55514 / 439 / 356 | 0.9663 | ✓ |
| g2_no_v2_rescue | g') no 末端亮點 v2 rescue | 0.9681 | -0.0002 | 0.9544 | 1.0000 | 1.0000 | 0.9385 / 0.9387 / 0.9859 | 55517 / 436 / 356 | 0.9662 | ✓ |
| g2_v2_rescue_cliff | g') v2 rescue on (cliff_safe setting) | 0.9681 | -0.0002 | 0.9544 | 1.0000 | 1.0000 | 0.9385 / 0.9387 / 0.9859 | 55517 / 436 / 356 | 0.9662 | ✓ |
| h_stage4 | h) reason = Stage-4 MBR sentence | 0.9682 | +0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.9665 | ✓ |
| h_mbr4 | h) reason = MBR re-run on Stage-4 fused cause probs | 0.9682 | +0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.9665 | ✓ |
| h_stage3_mbr | h) reason = MBR on Stage-3 cause probs | 0.9682 | +0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.9665 | ✓ |
| h_medoid_argmax | h) reason = medoid of argmax cause | 0.9682 | +0.0000 | 0.9546 | 1.0000 | 1.0000 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.9665 | ✓ |
| h_const_prior | h) reason = constant hedge (MBR under label prior) | 0.9007 | -0.0675 | 0.9546 | 0.7749 | 0.7527 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.8990 | ✓ |
| h_const_harmonic | h) reason = constant hedge (max harmonic mean) | 0.9208 | -0.0474 | 0.9546 | 0.8419 | 0.8094 | 0.9385 / 0.9394 / 0.9859 | 55514 / 439 / 356 | 0.9191 | ✓ |

**成因句選擇（reason_mode × MBR 候選池）**

| reason_mode | pool | MBR λ | 成因權重 | 總分 | F1_TEXT | TEXT exact / robust / blend / sub / mean3 / min3 | 子集 p10 | 選中 |
|---|---|---|---|---|---|---|---|---|
| stage4 | all | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 | ★ |
| stage4 | train | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| mbr4 | all | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| mbr4 | all | S | – | 0.9644 | 0.9876 | 1.0000 / 0.9635 / 0.9635 / 0.9994 / 0.9876 / 0.9635 | 0.9627 |  |
| mbr4 | all | 0.5 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| mbr4 | train | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| mbr4 | train | S | – | 0.9644 | 0.9876 | 1.0000 / 0.9635 / 0.9635 / 0.9994 / 0.9876 / 0.9635 | 0.9627 |  |
| mbr4 | train | 0.5 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| stage3_mbr | all | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| stage3_mbr | all | S | – | 0.9567 | 0.9620 | 1.0000 / 0.8915 / 0.8915 / 0.9945 / 0.9620 / 0.8915 | 0.9547 |  |
| stage3_mbr | all | 0.5 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| stage3_mbr | train | 0.0 | – | 0.9680 | 0.9998 | 1.0000 / 1.0000 / 1.0000 / 0.9995 / 0.9998 / 0.9995 | 0.9661 |  |
| stage3_mbr | train | S | – | 0.9567 | 0.9620 | 1.0000 / 0.8915 / 0.8915 / 0.9945 / 0.9620 / 0.8915 | 0.9547 |  |
| stage3_mbr | train | 0.5 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| medoid_argmax | all | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| medoid_argmax | train | 0.0 | – | 0.9681 | 1.0000 | 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 / 1.0000 | 0.9662 |  |
| const_prior | all | 0.0 | – | 0.9005 | 0.7749 | 0.8439 / 0.7527 / 0.7527 / 0.7281 / 0.7749 / 0.7281 | 0.8987 |  |
| const_prior | all | S | – | 0.8913 | 0.7440 | 0.8389 / 0.7259 / 0.7259 / 0.6671 / 0.7440 / 0.6671 | 0.8894 |  |
| const_prior | all | 0.5 | – | 0.9027 | 0.7819 | 0.8513 / 0.7654 / 0.7654 / 0.7292 / 0.7819 / 0.7292 | 0.9008 |  |
| const_prior | train | 0.0 | – | 0.9005 | 0.7749 | 0.8439 / 0.7527 / 0.7527 / 0.7281 / 0.7749 / 0.7281 | 0.8987 |  |
| const_prior | train | S | – | 0.8913 | 0.7440 | 0.8389 / 0.7259 / 0.7259 / 0.6671 / 0.7440 / 0.6671 | 0.8894 |  |
| const_prior | train | 0.5 | – | 0.9027 | 0.7819 | 0.8513 / 0.7654 / 0.7654 / 0.7292 / 0.7819 / 0.7292 | 0.9008 |  |
| const_harmonic | all | 0.0 | – | 0.9206 | 0.8419 | 0.9316 / 0.8094 / 0.8094 / 0.7847 / 0.8419 / 0.7847 | 0.9188 |  |
| const_harmonic | all | S | – | 0.9113 | 0.8108 | 0.9688 / 0.6746 / 0.6746 / 0.7890 / 0.8108 / 0.6746 | 0.9094 |  |
| const_harmonic | all | 0.5 | – | 0.9206 | 0.8419 | 0.9316 / 0.8094 / 0.8094 / 0.7847 / 0.8419 / 0.7847 | 0.9188 |  |
| const_harmonic | train | 0.0 | – | 0.9206 | 0.8419 | 0.9316 / 0.8094 / 0.8094 / 0.7847 / 0.8419 / 0.7847 | 0.9188 |  |
| const_harmonic | train | S | – | 0.9206 | 0.8419 | 0.9316 / 0.8094 / 0.8094 / 0.7847 / 0.8419 / 0.7847 | 0.9188 |  |
| const_harmonic | train | 0.5 | – | 0.9206 | 0.8419 | 0.9316 / 0.8094 / 0.8094 / 0.7847 / 0.8419 / 0.7847 | 0.9188 |  |

**學習式分數（logistic，於 OOF 候選擬合）樂觀度檢查**：in-sample vs 依 fold 交叉擬合 ROC-AUC

| 模態 | 模型 | n | 正例 | AUC in-sample | AUC cross-fit |
|---|---|---|---|---|---|
| EO | module | 30772 | 29803 | 0.9940 | 0.9525 |
| EO | anom | 30772 | 351 | 1.0000 | 0.9999 |
| EO | anom_det | 30772 | 351 | 1.0000 | 1.0000 |
| IR | module | 27887 | 26604 | 0.9962 | 0.9498 |
| IR | anom | 27887 | 440 | 0.9993 | 0.9944 |
| IR | anom_det | 27887 | 440 | 0.9933 | 0.9695 |

## 2A. 末端亮點 v2、異常分數融合與 v2 救援（策略 1.2 / 3 / 5.4）

### 2A.1 thermal_v2 驗證摘要（`diagnostics/thermal_v2_validation.json`，訓練集全部 IR GT 模組，與模型無關）

IR 模組 26701（hotspot 444、panel 26257）、IR 影像 1046。`v2_score` = mean(ECDF(Δself), ECDF(kNN z)) + 0.5·飽和比（ECDF = 全訓練 GT、無標籤）。

| 分數 | AUC（hotspot vs panel） | exact top-k（全部） | exact top-k（G02） | FP@recall 0.9 | FP 變化 vs v1 @0.9 |
|---|---|---|---|---|---|
| v1（全圖 P99.5 z） | 0.9455 | 0.687 | 0.295 | 2966 | 0.0% |
| Δself | 0.9783 | 0.778 | 0.984 | 1101 | -62.9% |
| kNN z | 0.9877 | 0.848 | 0.663 | 810 | -72.7% |
| v2_score | 0.9948 | 0.993 | 0.984 | 193 | -93.5% |
| v2_score（fold-honest ECDF） | 0.9946 | 0.993 | 0.984 | 203 | -93.2% |

| group | 模組 | hotspot | v1 | Δself | kNN z | v2_score |
|---|---|---|---|---|---|---|
| G01 | 2074 | 7 | 0.9992 | 0.9965 | 1.0000 | 0.9999 |
| G02 | 15863 | 190 | 0.9230 | 0.9996 | 0.9947 | 0.9996 |
| G03 | 487 | 31 | 0.9893 | 0.9955 | 0.9970 | 0.9978 |
| G04 | 2581 | 216 | 0.9967 | 0.9699 | 0.9929 | 0.9999 |

Δself 單獨在 G04 崩（整片模組升溫），kNN z 在 G04 近 1.0 → 救援規則兩者都看（各自門檻可為 0）。

**偽彩色往返模擬（train 灰階 → ironbow + AGC 截頂 + JPEG → 反演）= 測試集 200 張偽彩色 IR 的風險**

| 分數 | AUC 原始 | AUC 往返 | top-k 原始 | top-k 往返 | top-k 往返 G02 | 灰階定的門檻直接套用：recall 原始 → 往返 |
|---|---|---|---|---|---|---|
| v1_zglob | 0.9455 | 0.8942 | 0.687 | 0.570 | 0.032 | 0.90 → 0.315 |
| v2_dself | 0.9783 | 0.9003 | 0.778 | 0.603 | 0.684 | 0.90 → 0.784 |
| v2_zknn | 0.9877 | 0.9530 | 0.848 | 0.664 | 0.247 | 0.90 → 0.541 |
| v2_score | 0.9948 | 0.9831 | 0.993 | 0.769 | 0.479 | 0.90 → 0.678 |

往返後 panel 的 Δself 中位數 ×1.56；hotspot 峰值飽和比例 76.4%（panel 14.5%）。→ **絕對灰階門檻不可轉移**；Stage 5 的 v2 救援門檻一律是「該影像所屬 IR 域」的 ECDF 分位數（灰階：訓練 GT ECDF；偽彩色：往返模擬 GT ECDF），再加圖內排名條件。

**幾何 × 成因混淆（必讀）**：成因與 group 與尺寸完全綁定 {"hotspot_0": {"G04": 199}, "hotspot_1": {"G02": 190, "G01": 7}, "hotspot_2": {"G03": 31}, "hotspot_3": {"G04": 17}}；低解析（短邊 < 40px）比例 {"hotspot_0": 0.0, "hotspot_1": 0.964, "hotspot_2": 0.0, "hotspot_3": 0.0}，全體 0.741。因此 `low_res_flag`／熱區幾何在 train 上等同 group 指示器；Stage 5 的救援**不使用** `low_res_flag` 與幾何特徵，只用 Δself 與 kNN z 的域內分位數與圖內排名。

### 2A.2 異常分數 = 分割 + OBB + 兩個融合 v2 特徵之分類器的加權融合（OOF 搜尋，無 z>5 硬覆寫）

| 變體 | 模態 | w seg | w obb | w ConvNeXt | w Swin | w max(det) | 形式 |
|---|---|---|---|---|---|---|---|
| primary | EO | 0.405 | 0.495 | 0.100 | 0.000 | – | 線性加權 |
| primary | IR | 0.080 | 0.120 | 0.160 | 0.640 | – | 線性加權 |
| conservative | EO | 0.405 | 0.495 | 0.100 | 0.000 | – | 線性加權 |
| conservative | IR | 0.080 | 0.120 | 0.160 | 0.640 | – | 線性加權 |
| cliff_safe | EO | 0.405 | 0.495 | 0.100 | 0.000 | – | 線性加權 |
| cliff_safe | IR | 0.080 | 0.120 | 0.160 | 0.640 | – | 線性加權 |

線性加權 = anom_w·[w_cls·p_ConvNeXt + (1−w_cls)·p_Swin] + (1−anom_w)·[w_seg·f_seg + (1−w_seg)·f_obb]，權重在 OOF 上搜尋；`learned` = 同四個輸入（+ Stage 2 共識特徵）的 logistic，係數為原始特徵單位（v2 特徵刻意不放入，因灰階/偽彩色域不可轉移）。

等權融合（各 0.25）消融：總分 0.9672（Δ -0.0010），F1 hotspot / crack 0.9353 / 0.9859。

### 2A.3 v2 救援（策略 5.4：高信心 v2 訊號保底稀有熱斑召回）

v2 特徵來源 `stage3`（IR 候選覆蓋 100.0%；Stage 3 提供 27887 列、Stage 5 後備計算 0 列），偽彩色參考 ECDF = `rt`。規則：被保留（keep + NMS 後）且未達 t_anom 的 IR 候選，若 u_zknn、u_dself（域內 ECDF 分位數）皆超過門檻、在圖內 v2 排名前 r、且融合機率 ≥ 下限 → 升為 hotspot。格點 270 組（IR t_anom = 0.68）。

- **primary**：啟用 u_zknn≥0.98、u_dself≥0.98、圖內排名≤1、融合機率≥0.25（規則：OOF 總分與 50% 子集 p10 都要進步；結果：objective and subset p10 both improve，Δ總分 +0.00017、Δp10 +0.00034；檢查過 1 組）。
- **cliff_safe**：一律啟用 u_zknn≥0.98、u_dself≥0.99、圖內排名≤1、融合機率≥0.25（在總分損失 ≤ 2.0% 內取稀有群配對數最多、G05~G12 誤報最少；可行）。

| 設定 | 門檻 | Δ總分 | ΔF1 hotspot | 救援數 | TP(IoU≥0.5) | FP | 其中 G05~G12 FP | 救回稀有 GT（hotspot_1@G01 / hotspot_2 / hotspot_3） | 救回稀有 GT 合計 |
|---|---|---|---|---|---|---|---|---|---|
| 總分最佳格點（primary 幾何） | u_zknn≥0.98、u_dself≥0.98、圖內排名≤1、融合機率≥0.25 | +0.00017 | +0.0007 | 3 | 2 | 1 | 1 | 0 / 0 / 0 | 0 |
| cliff 設定（primary 幾何） | u_zknn≥0.98、u_dself≥0.99、圖內排名≤1、融合機率≥0.25 | +0.00000 | +0.0000 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| 最終 primary | u_zknn≥0.98、u_dself≥0.98、圖內排名≤1、融合機率≥0.25 | +0.00017 | +0.0007 | 3 | 2 | 1 | 1 | 0 / 0 / 0 | 0 |
| 最終 conservative | u_zknn≥0.98、u_dself≥0.98、圖內排名≤1、融合機率≥0.25 | +0.00693 | +0.0295 | 33 | 30 | 3 | 1 | 6 / 1 / 0 | 7 |
| 最終 cliff_safe | u_zknn≥0.98、u_dself≥0.99、圖內排名≤1、融合機率≥0.25 | +0.00000 | +0.0000 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |

| GT 群 | GT 數 | 配對（無救援） | 配對（cliff_safe 救援） | 救回 | 失去 |
|---|---|---|---|---|---|
| hotspot_1@G01 | 7 | 7 | 7 | 0 | 0 |
| hotspot_2 | 31 | 30 | 30 | 0 | 0 |
| hotspot_3 | 17 | 17 | 17 | 0 | 0 |
| all_hotspot | 444 | 437 | 437 | 0 | 0 |

無救援時：稀有群配對 54、G05~G12 hotspot 預測 0；救援 FP 依 group：{}；TP 依成因：{}。（稀有群 crack_2 / hotspot_2 為同一批實體模組、各 fold 皆有 → OOF 配對偏樂觀。）

**域轉移檢查（全部訓練 IR GT 模組；只套規則的 v2 部分，未含融合機率下限 → 上界）**

| 設定 | 域 | hotspot 命中率 | 稀有群命中率（hotspot_1@G01 / hotspot_2 / hotspot_3） | panel 誤標數 | panel 誤標率 | G05~G12 誤標 |
|---|---|---|---|---|---|---|
| best | 灰階（OOF 條件） | 13.1% | 100.0% / 35.5% / 5.9% | 61 | 0.2% | 59 |
| best | 偽彩色往返（rt 參考） | 3.6% | 71.4% / 32.3% / 0.0% | 22 | 0.1% | 20 |
| best | 偽彩色往返＋灰階門檻（不做域校正） | 10.1% | 100.0% / 35.5% / 0.0% | 70 | 0.3% | 27 |
| cliff | 灰階（OOF 條件） | 4.5% | 100.0% / 12.9% / 5.9% | 51 | 0.2% | 50 |
| cliff | 偽彩色往返（rt 參考） | 1.4% | 14.3% / 12.9% / 0.0% | 14 | 0.1% | 12 |
| cliff | 偽彩色往返＋灰階門檻（不做域校正） | 7.2% | 100.0% / 35.5% / 0.0% | 27 | 0.1% | 25 |

**測試集救援數（依 IR 域）**：偽彩色的每百張救援數若遠高於灰階，代表域轉移出問題。

| 提交 | 救援 | IR 域 | 影像 | hotspot 輸出 | 其中救援 | 每百張救援 | 有救援的影像 |
|---|---|---|---|---|---|---|---|
| primary | 啟用 | gray | 496 | 40 | 3 | 0.6 | 3 |
| primary | 啟用 | pseudo | 200 | 87 | 1 | 0.5 | 1 |
| conservative | 啟用 | gray | 496 | 39 | 39 | 7.86 | 39 |
| conservative | 啟用 | pseudo | 200 | 2 | 2 | 1.0 | 2 |
| cliff_safe | 啟用 | gray | 496 | 58 | 0 | 0.0 | 0 |
| cliff_safe | 啟用 | pseudo | 200 | 409 | 0 | 0.0 | 0 |

**測試 IR 候選的域校正檢查（無標籤）**：高分位數以上候選比例在兩域應同量級。

| 域 | 影像 | 候選 | Δself 中位數 | u_dself≥.98 | u_dself≥.995 | u_zknn≥.98 | u_zknn≥.995 |
|---|---|---|---|---|---|---|---|
| 灰階 IR（灰階參考） | 496 | 13090 | 19.4 | 2.2% | 0.7% | 1.9% | 0.8% |
| 偽彩色 IR（往返參考） | 200 | 16680 | 49.5 | 2.3% | 1.0% | 0.1% | 0.0% |
| 偽彩色 IR（灰階參考＝不做域校正） | – | 16680 | – | 21.2% | 3.8% | 0.0% | 0.0% |

## 3. 問題一：反光誤判是否歸零（G05~G12 純正常群組之異常誤報）

| 模型 | G05~G12 影像數 | 異常預測數 | 誤報數 | 其中 hotspot | 其中 crack |
|---|---|---|---|---|---|
| V1 primary (OOF) | 466 | 9 | 1 | 1 | 0 |
| V1 conservative (OOF) | 466 | 7 | 1 | 1 | 0 |
| V1 cliff_safe (OOF) | 466 | 16 | 8 | 8 | 0 |
| 官方 baseline（in-sample） | 全部 | 35 | 27 | 26 | 1 |

| group | V1 primary hotspot 誤報 | V1 primary crack 誤報 | baseline hotspot 誤報 | baseline crack 誤報 |
|---|---|---|---|---|
| G05 | 0 | 0 | 1 | 0 |
| G06 | 0 | 0 | 0 | 0 |
| G07 | 0 | 0 | 5 | 1 |
| G08 | 0 | 0 | 0 | 0 |
| G09 | 0 | 0 | 1 | 0 |
| G10 | 0 | 0 | 16 | 0 |
| G11 | 0 | 0 | 2 | 0 |
| G12 | 1 | 0 | 1 | 0 |

V1 primary 各 group 明細：G07: {'crack:match_iou>=0.5': 8}；G12: {'hotspot:fp_on_normal_panel': 1}

**結論**：G05~G12 異常誤報 尚未歸零（1 個），但已低於 baseline。注意 baseline 為 in-sample（偵測器看過這些圖），V1 為 OOF，同數量下 V1 的泛化意義更強；若 plan_v2 仍見反光誤報集中於少數 group，才需要更強的偏振/高光修復網路。

## 4. 問題二：定位殘差來源（密集小 tile 漏檢 vs 角點偏移 → SAHI 或角點精修）

Recall 側：每個 GT 的損失 = 1 − r(g)；Precision 側：每個預測的損失 = 1 − s(p)（重複框 s=0）。`_dense` = 位於 ≥40 個 GT 的密集影像或短邊 < 60px(EO)/30px(IR) 之小 tile。

**Recall 損失分解**

| 模態 | 類別 | 類型 | 件數 | 損失和 | 占該類損失 |
|---|---|---|---|---|---|
| EO | crack | corner_offset | 352 | 3.3 | 100.0% |
| EO | solar_panel | corner_offset | 28918 | 1475.4 | 86.7% |
| EO | solar_panel | merged_dense | 372 | 171.0 | 10.1% |
| EO | solar_panel | over_split_dense | 242 | 41.8 | 2.5% |
| EO | solar_panel | wrong_class | 5 | 5.0 | 0.3% |
| EO | solar_panel | over_split | 11 | 3.7 | 0.2% |
| EO | solar_panel | missed_dense_small | 3 | 3.0 | 0.2% |
| EO | solar_panel | poor_overlap | 2 | 1.0 | 0.1% |
| IR | hotspot | corner_offset | 433 | 19.9 | 64.4% |
| IR | hotspot | missed_dense_small | 5 | 5.0 | 16.2% |
| IR | hotspot | wrong_class | 5 | 5.0 | 16.2% |
| IR | hotspot | missed_large | 1 | 1.0 | 3.2% |
| IR | solar_panel | corner_offset | 25891 | 1871.4 | 92.1% |
| IR | solar_panel | merged_dense | 238 | 125.3 | 6.2% |
| IR | solar_panel | over_split_dense | 116 | 24.8 | 1.2% |
| IR | solar_panel | missed_dense_small | 3 | 3.0 | 0.1% |
| IR | solar_panel | merged | 3 | 3.0 | 0.1% |
| IR | solar_panel | poor_overlap_dense | 4 | 2.4 | 0.1% |
| IR | solar_panel | wrong_class | 2 | 2.0 | 0.1% |

**Precision 損失分解**

| 模態 | 類別 | 類型 | 件數 | 損失和 | 占該類損失 |
|---|---|---|---|---|---|
| EO | crack | fp_wrong_class | 4 | 4.0 | 59.9% |
| EO | crack | offset | 352 | 2.7 | 40.1% |
| EO | solar_panel | offset | 29071 | 1328.6 | 87.9% |
| EO | solar_panel | merged_over_gts | 288 | 176.3 | 11.7% |
| EO | solar_panel | duplicate | 7 | 7.0 | 0.5% |
| IR | hotspot | offset | 433 | 16.6 | 73.4% |
| IR | hotspot | fp_wrong_class | 6 | 6.0 | 26.6% |
| IR | solar_panel | offset | 25985 | 1485.4 | 93.0% |
| IR | solar_panel | merged_over_gts | 153 | 101.0 | 6.3% |
| IR | solar_panel | duplicate | 8 | 8.0 | 0.5% |
| IR | solar_panel | fp_wrong_class | 2 | 2.0 | 0.1% |

**判定**（solar_panel recall 損失）：密集/小 tile 相關（漏檢+合併+過切）= 371.1，角點偏移/對位不佳 = 3347.9，大模組漏檢 = 0.0。→ plan_v2 建議：**角點關鍵點回歸精修（角點偏移為主）**。

## 5. 問題三：跨場域偽標籤（Pseudo-Labeling）啟動條件

無標註品質訊號：由於非黑遮罩 = GT 聯集（EO IoU 1.0000、IR 0.9992），**預測框聯集 vs 遮罩的 IoU** 可直接估計測試圖的定位品質；另以 5-fold × 雙架構 × TTA 的來源投票率 `f_vote` 與角點離散度 `corner_std` 衡量共識。

| 模態 | IR 偽彩色 | 影像數 | mask IoU p50 | mask IoU p10 | 就緒影像數 | 就緒比例 |
|---|---|---|---|---|---|---|
| EO | 否 | 696 | 0.9918 | 0.9831 | 591 | 84.9% |
| IR | 否 | 496 | 0.9796 | 0.9567 | 299 | 60.3% |
| IR | 是 | 200 | 0.9668 | 0.9539 | 74 | 37.0% |

就緒 = 該圖 ≥90% 的輸出物件高共識（f_vote ≥ 0.75 且 corner_std ≤ 0.05）且 mask IoU ≥ 0.97。

| 模態 | IR 偽彩色 | 物件數 | f_vote p10 | f_vote p50 | 高共識比例 | 遮罩補回比例 |
|---|---|---|---|---|---|---|
| EO | 否 | 36364 | 1.00 | 1.00 | 93.7% | 0.0% |
| IR | 否 | 11340 | 1.00 | 1.00 | 91.9% | 0.3% |
| IR | 是 | 16339 | 1.00 | 1.00 | 99.6% | 0.0% |

OOF 校準（候選框 gt_iou ≥ 0.5 的比例 vs f_vote）：f_vote≈0.25: 8.4% (n=1555)，f_vote≈0.50: 38.5% (n=999)，f_vote≈0.75: 97.5% (n=3382)，f_vote≈1.00: 99.8% (n=52723)；高共識候選 precision = 99.9%。

OOF 驗證此訊號：每圖 mask IoU 與 panel F1 的 Spearman = 0.801；mask IoU ≥ 0.97 的 1674 張圖 panel F1 平均 0.9760（全部 0.9632）。

測試集輸出異常之 Stage-3 雙架構分歧 |p_convnext − p_swin|：p50 0.026、p90 0.227（n=168）。

**建議**：plan_v2 自訓練只取「就緒」影像的全部框（panel）＋雙架構一致且 p_anom 高/低極端的異常（避免把不確定異常當負例），偽彩色 IR 若就緒比例明顯低於灰階，優先以這批補強場域落差。

## 6. 問題四：各階段耗時與峰值顯存（審查重現性）

| 階段 | 記錄數 | 分鐘（記錄區間聯集） | 峰值 torch GB | 峰值 nvidia-smi GB（含其他程序） | 最耗時區塊 |
|---|---|---|---|---|---|
| run_v1 | 105 | 2175.4 | 0.00 | 23.49 | run_v1/S2_train_EO_obb_f2 (5623s)；run_v1/S2_train_EO_obb_f3 (5619s)；run_v1/S2_train_EO_obb_f4 (5602s)；run_v1/S2_train_EO_obb_f1 (5537s) |
| stage0 | 24 | 4.6 | 1.20 | 1.15 | stage0_baseline.usage_a (95s)；stage0_baseline.train_detect.EO (44s)；stage0_baseline.train_detect.IR (32s)；stage0_bertbank.hedges (30s) |
| stage1 | 46 | 6.3 | 0.00 | 16.76 | stage1/images (1742 pairs) (58s)；stage1/images (1742 pairs) (56s)；stage1/folds (33s)；stage1/folds (33s) |
| stage2 | 96 | 1496.5 | 22.96 | 23.49 | stage2/train EO_obb f2 (40 ep, 1536px, b4) (5622s)；stage2/train EO_obb f3 (40 ep, 1536px, b4) (5617s)；stage2/train EO_obb f4 (40 ep, 1536px, b4) (5600s)；stage2/train EO_obb f1 (40 ep, 1536px, b4) (5535s) |
| stage3 | 60 | 451.3 | 20.45 | 21.65 | stage3/train/IR/swin/fold0 (1045s)；stage3/train/IR/swin/fold3 (1042s)；stage3/predict/EO/swin/fold2 (1038s)；stage3/train/IR/swin/fold1 (1032s) |
| stage4 | 35 | 205.6 | 16.85 | 17.69 | stage4_vlm.fold1 (2490s)；stage4_vlm.fold0 (2452s)；stage4_vlm.fold3 (2420s)；stage4_vlm.fold4 (2413s) |
| stage5 | 26 | 17.1 | 0.00 | 0.00 | stage5_search/search (457s)；stage5_search/refine (264s)；stage5_search/search/r1_EO (100 trials) (148s)；stage5_search/search/r0_EO (100 trials) (147s) |

GPU 監控：5254 筆取樣，整體峰值 23.49 GB，最高溫 77.0 °C，最高功耗 223.86 W。nvidia-smi 峰值包含同時執行之其他 agent/階段，torch 峰值才是單一程序需求。

推論相關區塊（審查時需重現的部分）：stage1b/ironbow (200 pseudo-colour test IR) 0.3s / 0 GB；stage1b/ironbow (200 pseudo-colour test IR) 2.8s / 0 GB；stage1b/ironbow (200 pseudo-colour test IR) 3.7s / 0 GB；stage2/infer oof EO_seg f0 (214 imgs x 2 tta) 25.9s / 2.86 GB；stage2/infer oof EO_obb f0 (214 imgs x 2 tta) 21.1s / 1.86 GB；stage2/infer oof IR_seg f0 (214 imgs x 2 tta) 26.2s / 3.58 GB；stage2/infer oof IR_obb f0 (214 imgs x 2 tta) 17.2s / 2.35 GB；stage2/infer oof EO_seg f1 (204 imgs x 2 tta) 34.1s / 2.89 GB；stage2/infer oof EO_obb f1 (204 imgs x 2 tta) 24.1s / 1.86 GB；stage2/infer oof IR_seg f1 (204 imgs x 2 tta) 25.8s / 3.62 GB；stage2/infer oof IR_obb f1 (204 imgs x 2 tta) 14.5s / 2.35 GB；stage2/infer oof EO_seg f2 (208 imgs x 2 tta) 30.3s / 2.85 GB

Stage 5 本身為純 CPU（決策函數 + 評分），不需 GPU；最終推論採逐模型載入/釋放，單程序峰值顯存 = 上表各推論區塊的最大值。

## 7. 提交檔統計（vs 官方 baseline 提交）

| 提交 | 物件 | panel | hotspot | crack | 成因群分布 | bytes |
|---|---|---|---|---|---|---|
| primary | 64043 | 63875 | 127 | 41 | {"crack": {"crack_1": 25, "crack_2": 16}, "hotspot": {"hotspot_1": 125, "hotspot_3": 2}} | 6356231 |
| conservative | 64043 | 63988 | 41 | 14 | {"crack": {"crack_2": 14}, "hotspot": {"hotspot_1": 39, "hotspot_3": 2}} | 6347713 |
| cliff_safe | 64043 | 63521 | 467 | 55 | {"crack": {"crack_1": 39, "crack_2": 16}, "hotspot": {"hotspot_1": 459, "hotspot_2": 1, "hotspot_3": 7}} | 6384679 |
| official baseline | 65186 | 64522 | 612 | 52 | {"crack": {"crack_0": 28, "crack_2": 24}, "hotspot": {"hotspot_0": 52, "hotspot_1": 155, "hotspot_2": 404, "hotspot_3": 1}} | – |

cliff_safe 成因句改寫未採用（OOF 改寫 0 句：總分 0.9668 → 0.9668、p10 0.9648 → 0.9648）。

## 8. 已知限制與注意事項

- **Fold 洩漏（稀有實體模組）**：G03: folds [0, 1, 2, 3, 4]、每 fold 影像 [5, 5, 4, 5, 4]；G04: folds [0, 1, 2, 3, 4]、每 fold 影像 [67, 66, 53, 64, 55]；G07: folds [0, 1, 2, 3, 4]、每 fold 影像 [13, 11, 10, 11, 13]。crack_2（外力撞擊，G07）與 hotspot_2（旁路二極體，G03）各來自同一批實體模組，出現在所有 fold → 這兩群的 OOF 配對率/文字分數偏樂觀；跨 fold 的近重複場景對（D<0.06）比例 0.0754，跨 fold 被切開的場景段 38/166。
- 官方 baseline 稽核為 in-sample，與 V1 OOF 比較時 baseline 被高估。
- 評分以 `fastscore`（精確）取代 PLAN.md 的 `work/score.py`（合併框上 precision 略高估）。
- 偽彩色測試 IR（200/696）：OOF 全為灰階，無法直接量測救援/融合在偽彩色域的表現；v2 救援以域內 ECDF 分位數避免灰階門檻外推，第 2A.3 節的往返模擬檢查與測試集分域救援數是唯一佐證。
- 熱區幾何／`low_res_flag` 在訓練集與成因、group、尺寸完全混淆（見 2A.1）；Stage 5 救援刻意不使用它們。
- F1_TEXT 的隱藏參考句未知：`exact`（S，假設參考句 = 訓練句）偏樂觀、`robust`（S_loo）偏悲觀、`sub`（隨機半數參考）居中；搜尋目標與 Stage 4 一致（預設 `mean3`），三者差距即文字分數的不確定區間。
- 學習式分數模型（若被選用）：OOF 評估用「不含該 fold」擬合的係數（交叉擬合），測試集用全部 OOF 擬合的係數；AUC 對照見第 2 節。
- 子集穩健度以影像為單位隨機切半，平台的 Public/Private 實際切法未知。

## 9. OOF 失分最多的 50 張（`diagnostics/worst_cases_vis/`）

估計損失 = 0.7 × 該圖在各類別 recall/precision 缺口中的占比（依類別總量正規化，1 個異常 ≈ 100 片 panel）+ 0.3 × 該圖在各成因群文字缺口中的占比。左 GT、右 V1 primary；綠 panel、紅 crack、橘 hotspot。

| # | key | group | fold | 估計損失 | F1 panel / hotspot / crack | 圖 |
|---|---|---|---|---|---|---|
| 1 | train/IR/image/train_0099.jpg | G03 | 4 | 0.00165 | 0.967 / 0.0 / – | [img](worst_cases_vis/01_train_0099_IR.jpg) |
| 2 | train/EO/image/train_0457.jpg | G07 | 4 | 0.00129 | 0.987 / – / 0.949 | [img](worst_cases_vis/02_train_0457_EO.jpg) |
| 3 | train/EO/image/train_0271.jpg | G07 | 3 | 0.00129 | 0.982 / – / 0.95 | [img](worst_cases_vis/03_train_0271_EO.jpg) |
| 4 | train/EO/image/train_0294.jpg | G07 | 0 | 0.00128 | 0.976 / – / 0.959 | [img](worst_cases_vis/04_train_0294_EO.jpg) |
| 5 | train/EO/image/train_0032.jpg | G07 | 3 | 0.00128 | 0.988 / – / 0.964 | [img](worst_cases_vis/05_train_0032_EO.jpg) |
| 6 | train/EO/image/train_0893.jpg | G07 | 1 | 0.00128 | 0.988 / – / 0.972 | [img](worst_cases_vis/06_train_0893_EO.jpg) |
| 7 | train/EO/image/train_0936.jpg | G07 | 1 | 0.00127 | 0.991 / – / 0.977 | [img](worst_cases_vis/07_train_0936_EO.jpg) |
| 8 | train/EO/image/train_0007.jpg | G07 | 2 | 0.00126 | 0.995 / – / 0.995 | [img](worst_cases_vis/08_train_0007_EO.jpg) |
| 9 | train/EO/image/train_0479.jpg | G07 | 2 | 0.00126 | 0.995 / – / 0.997 | [img](worst_cases_vis/09_train_0479_EO.jpg) |
| 10 | train/IR/image/train_0883.jpg | G02 | 2 | 0.00061 | 0.611 / 0.0 / – | [img](worst_cases_vis/10_train_0883_IR.jpg) |
| 11 | train/IR/image/train_0578.jpg | G04 | 3 | 0.00057 | 0.981 / 0.976 / – | [img](worst_cases_vis/11_train_0578_IR.jpg) |
| 12 | train/IR/image/train_0738.jpg | G04 | 4 | 0.00057 | 0.971 / 0.978 / – | [img](worst_cases_vis/12_train_0738_IR.jpg) |
| 13 | train/IR/image/train_0815.jpg | G02 | 2 | 0.00057 | 0.763 / 0.0 / – | [img](worst_cases_vis/13_train_0815_IR.jpg) |
| 14 | train/IR/image/train_0901.jpg | G04 | 0 | 0.00057 | 0.976 / 0.983 / – | [img](worst_cases_vis/14_train_0901_IR.jpg) |
| 15 | train/IR/image/train_0910.jpg | G04 | 2 | 0.00057 | 0.979 / 0.983 / – | [img](worst_cases_vis/15_train_0910_IR.jpg) |
| 16 | train/IR/image/train_0232.jpg | G04 | 3 | 0.00057 | 0.978 / 0.987 / – | [img](worst_cases_vis/16_train_0232_IR.jpg) |
| 17 | train/IR/image/train_0319.jpg | G02 | 2 | 0.00057 | 0.772 / 0.0 / – | [img](worst_cases_vis/17_train_0319_IR.jpg) |
| 18 | train/IR/image/train_0385.jpg | G04 | 1 | 0.00057 | 0.975 / 0.987 / – | [img](worst_cases_vis/18_train_0385_IR.jpg) |
| 19 | train/IR/image/train_0198.jpg | G04 | 3 | 0.00057 | 0.979 / 0.987 / – | [img](worst_cases_vis/19_train_0198_IR.jpg) |
| 20 | train/IR/image/train_0120.jpg | G04 | 0 | 0.00057 | 0.975 / 0.988 / – | [img](worst_cases_vis/20_train_0120_IR.jpg) |
| 21 | train/IR/image/train_0499.jpg | G04 | 4 | 0.00057 | 0.976 / 0.988 / – | [img](worst_cases_vis/21_train_0499_IR.jpg) |
| 22 | train/IR/image/train_0534.jpg | G04 | 3 | 0.00057 | 0.978 / 0.989 / – | [img](worst_cases_vis/22_train_0534_IR.jpg) |
| 23 | train/IR/image/train_0852.jpg | G02 | 2 | 0.00057 | 0.781 / 0.0 / – | [img](worst_cases_vis/23_train_0852_IR.jpg) |
| 24 | train/IR/image/train_0596.jpg | G04 | 0 | 0.00057 | 0.977 / 0.992 / – | [img](worst_cases_vis/24_train_0596_IR.jpg) |
| 25 | train/IR/image/train_0025.jpg | G02 | 2 | 0.00057 | 0.78 / 0.0 / – | [img](worst_cases_vis/25_train_0025_IR.jpg) |
| 26 | train/IR/image/train_0641.jpg | G02 | 2 | 0.00056 | 0.792 / 0.0 / – | [img](worst_cases_vis/26_train_0641_IR.jpg) |
| 27 | train/IR/image/train_0873.jpg | G02 | 2 | 0.00056 | 0.795 / 0.0 / – | [img](worst_cases_vis/27_train_0873_IR.jpg) |
| 28 | train/IR/image/train_0047.jpg | G03 | 2 | 0.00055 | 0.88 / 0.89 / – | [img](worst_cases_vis/28_train_0047_IR.jpg) |
| 29 | train/IR/image/train_0121.jpg | G03 | 2 | 0.00055 | 0.868 / 0.895 / – | [img](worst_cases_vis/29_train_0121_IR.jpg) |
| 30 | train/IR/image/train_0249.jpg | G02 | 2 | 0.00054 | 0.847 / 0.0 / – | [img](worst_cases_vis/30_train_0249_IR.jpg) |
| 31 | train/IR/image/train_0934.jpg | G04 | 4 | 0.00054 | 0.901 / 0.655 / – | [img](worst_cases_vis/31_train_0934_IR.jpg) |
| 32 | train/IR/image/train_0151.jpg | G02 | 2 | 0.00054 | 0.863 / 0.0 / – | [img](worst_cases_vis/32_train_0151_IR.jpg) |
| 33 | train/IR/image/train_0331.jpg | G03 | 2 | 0.00049 | 0.872 / 0.945 / – | [img](worst_cases_vis/33_train_0331_IR.jpg) |
| 34 | train/IR/image/train_0794.jpg | G03 | 4 | 0.00049 | 0.961 / 0.941 / – | [img](worst_cases_vis/34_train_0794_IR.jpg) |
| 35 | train/IR/image/train_0343.jpg | G03 | 3 | 0.00047 | 0.962 / 0.959 / – | [img](worst_cases_vis/35_train_0343_IR.jpg) |
| 36 | train/IR/image/train_0117.jpg | G03 | 3 | 0.00047 | 0.968 / 0.962 / – | [img](worst_cases_vis/36_train_0117_IR.jpg) |
| 37 | train/IR/image/train_0295.jpg | G03 | 1 | 0.00047 | 0.958 / 0.963 / – | [img](worst_cases_vis/37_train_0295_IR.jpg) |
| 38 | train/IR/image/train_0732.jpg | G03 | 4 | 0.00047 | 0.964 / 0.965 / – | [img](worst_cases_vis/38_train_0732_IR.jpg) |
| 39 | train/IR/image/train_0790.jpg | G03 | 1 | 0.00047 | 0.968 / 0.965 / – | [img](worst_cases_vis/39_train_0790_IR.jpg) |
| 40 | train/IR/image/train_0111.jpg | G03 | 3 | 0.00047 | 0.96 / 0.966 / – | [img](worst_cases_vis/40_train_0111_IR.jpg) |
| 41 | train/IR/image/train_0937.jpg | G03 | 0 | 0.00046 | 0.975 / 0.972 / – | [img](worst_cases_vis/41_train_0937_IR.jpg) |
| 42 | train/IR/image/train_0912.jpg | G03 | 3 | 0.00046 | 0.963 / 0.973 / – | [img](worst_cases_vis/42_train_0912_IR.jpg) |
| 43 | train/IR/image/train_0760.jpg | G03 | 0 | 0.00045 | 0.959 / 0.977 / – | [img](worst_cases_vis/43_train_0760_IR.jpg) |
| 44 | train/IR/image/train_0871.jpg | G03 | 0 | 0.00045 | 0.972 / 0.978 / – | [img](worst_cases_vis/44_train_0871_IR.jpg) |
| 45 | train/IR/image/train_0653.jpg | G03 | 1 | 0.00045 | 0.962 / 0.981 / – | [img](worst_cases_vis/45_train_0653_IR.jpg) |
| 46 | train/IR/image/train_0706.jpg | G04 | 4 | 0.00036 | 0.971 / 0.969 / – | [img](worst_cases_vis/46_train_0706_IR.jpg) |
| 47 | train/IR/image/train_0190.jpg | G04 | 1 | 0.00036 | 0.976 / 0.974 / – | [img](worst_cases_vis/47_train_0190_IR.jpg) |
| 48 | train/IR/image/train_0454.jpg | G04 | 4 | 0.00036 | 0.974 / 0.977 / – | [img](worst_cases_vis/48_train_0454_IR.jpg) |
| 49 | train/IR/image/train_0449.jpg | G04 | 4 | 0.00035 | 0.974 / 0.986 / – | [img](worst_cases_vis/49_train_0449_IR.jpg) |
| 50 | train/IR/image/train_0642.jpg | G04 | 1 | 0.00035 | 0.975 / 0.986 / – | [img](worst_cases_vis/50_train_0642_IR.jpg) |

