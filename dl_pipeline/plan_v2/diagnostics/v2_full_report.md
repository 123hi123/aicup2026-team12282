# plan_v2 完整報告

產生時間 2026-11-23 10:48:03；schedule `reduced`；smoke = 否；樹 `/home/joe/aicup/plan_v2`。所有提交檔都不會被自動上傳。

## 1. 驗收表（合約第 14 節）

正式判定由 `v2_run_stage.py check` 產生（`diagnostics/run_v2_check.json`）；此表為同一批數字的摘要。

| # | 檢查 | 狀態 | 數值 |
|---|---|---|---|
| 1 | 偽彩色 hotspot 數量（primary IR_pseudo 嚴格介於 87 與 1091；count guard 範圍） | PASS | {"primary_ir_pseudo_hotspots": 150, "range": [88, 1090]} |
| 2 | 稀有灰階場景（test_612 / test_147 至少 1 個、test_413 為 0；test_017 僅 WARN） | WARN | {"not_pass": {"test_017": {"v2_L1_pseudo_only": "WARN", "v2_L2": "WARN", "v2_L3": "WARN", "v2_primary": "WARN", "v2_high_prec": "WARN", "v2_cliff_safe": "WARN"}}, "outside_run": []} |
| 3 | 成因句（非逐字 hotspot 的 hedge 率 0、vlm_cover 100 %、跨模態矛盾 0） | PASS | {"files": {"primary": {"hedge_n": 0, "hedge_rate": 0.0, "vlm_cover": 1.0, "contradictions": 0, "xmc_n": 0, "coverage_n": 0, "verbatim_n": 179, "verbatim_h0_n": 88, "eo_hedge_n": 2, "nonverbatim_hotspots": 165}, "high_prec": {"hedge_n": 0, "hedge_rate": 0.0, "vlm_cover": 1.0, "contradictions": 0, "xmc_n": 0, "coverage_n": 0, "ve… |
| 4 | 角點貼合（OOF `corner_offset` loss 與 `corner_px` 低於 v1；EO 為同條件比較） | EO: PASS / IR: PASS | {"EO": {"corner_offset_v1": 1478.7389839346008, "corner_offset_v2": 1456.5645365654286, "corner_px_v1": 1.332412186428856, "corner_px_v2": 1.2966111699565213}, "IR": {"corner_offset_v1": 1891.326110153449, "corner_offset_v2": 1281.6262804763664, "corner_px_v1": 0.945988847018014, "corner_px_v2": 0.8229279870610705}} |
| 5 | cliff guard（`probeC_gray` 逐字覆蓋 100 %；cliff_safe 每個 hotspot cluster 至少 1 句） | PASS | {"probeC_gray": {"primary": {"n": 179, "n_verbatim": 179}, "high_prec": {"n": 179, "n_verbatim": 179}, "cliff_safe": {"n": 179, "n_verbatim": 179}, "L1_pseudo_only": {"n": 179, "n_verbatim": 179}, "L2": {"n": 179, "n_verbatim": 179}, "L3": {"n": 179, "n_verbatim": 179}}, "clusters_missing": {}} |
| 6 | 隔離（plan_v1 未被改動、無 write guard 違規） | INFO | {"write_guard_violations": false, "note": "the v1 manifest comparison is done by `v2_run_stage.py check` (step V_check, after this report): see diagnostics/run_v2_check.json"} |

## 2. OOF 分數（strict folds；以 v1 fastscore 重新計分）

A = EO + IR_gray（原圖）；B = 0.7·F1_TIoU(EO + IR_pseudo 陣列影像) + 0.3·F1_TEXT(EO + 全部 IR_pseudo)，IR_pseudo = 訓練 IR 的 AGC 模擬複本；B_all = 全部 agc 影像都計 TIoU；mix 依 `stage5.objective` 加權。文字分數用題庫矩陣 S（exact），非題庫句記 0。EO 的 OOF 來自 v1 洩漏 folds，屬樂觀值。

| variant | 目標 | score | F1_TIoU | F1_TEXT | F1 panel | F1 hotspot | F1 crack | 影像數 | 備註 |
|---|---|---|---|---|---|---|---|---|---|
| primary | A | 0.9754 | 0.9649 | 1.0000 | 0.9481 | 0.9599 | 0.9866 | 2092 |  |
| primary | B | 0.9675 | 0.9536 | 1.0000 | 0.9456 | 0.9286 | 0.9866 | 1309 |  |
| primary | B_all | 0.9673 | 0.9532 | 1.0000 | 0.9463 | 0.9268 | 0.9866 | 2092 |  |
| primary | mix | 0.9731 |  |  |  |  |  | 2092 |  |
| high_prec | A | 0.9639 | 0.9485 | 1.0000 | 0.9477 | 0.9112 | 0.9866 | 2092 |  |
| high_prec | B | 0.9604 | 0.9435 | 1.0000 | 0.9454 | 0.8984 | 0.9866 | 1309 |  |
| high_prec | B_all | 0.9655 | 0.9507 | 1.0000 | 0.9463 | 0.9194 | 0.9866 | 2092 |  |
| high_prec | mix | 0.9629 |  |  |  |  |  | 2092 |  |
| cliff_safe | A | 0.9634 | 0.9478 | 1.0000 | 0.9476 | 0.9091 | 0.9866 | 2092 |  |
| cliff_safe | B | 0.9565 | 0.9379 | 1.0000 | 0.9454 | 0.8817 | 0.9866 | 1309 |  |
| cliff_safe | B_all | 0.9522 | 0.9317 | 1.0000 | 0.9457 | 0.8628 | 0.9866 | 2092 |  |
| cliff_safe | mix | 0.9614 |  |  |  |  |  | 2092 |  |

`s5v2_search` 自己記錄的目標值（`configs/stage5_v2*_params.json["meta"]`，文字計分方式可能不同）：

| variant | meta |
|---|---|
| primary | {"variant": "primary", "text_score": "mean3", "objective": {"A": 0.9753981983339377, "B": 0.9674967881620256, "B_all": 0.9672723086677273, "mix": 0.9731276781695952}, "guard": {"A": true, "B": true}, "subset_p10": {"A": 0.9695502188195634, "B": 0.9599931977461047, "mix": 0.9676829963649607}, "eo_oof_leaky_v1": true, "eo_frozen_to_v1": true, "vlm_oof_leaky": true, "array": {"array_min": 28, "n_pse… |
| high_prec | {"variant": "high_prec", "text_score": "mean3", "objective": {"A": 0.9639429412065965, "B": 0.9604291732390626, "B_all": 0.9655194683009332, "mix": 0.96293323776765}, "guard": {"A": true, "B": true}, "subset_p10": {"A": 0.9510822751341774, "B": 0.9475776463658467, "mix": 0.9497618196105566}, "eo_oof_leaky_v1": true, "eo_frozen_to_v1": true, "vlm_oof_leaky": true, "array": {"array_min": 28, "n_pse… |
| cliff_safe | {"variant": "cliff_safe", "text_score": "mean3", "objective": {"A": 0.9634323343572817, "B": 0.9565023899691976, "B_all": 0.9521978452284623, "mix": 0.9614409710273724}, "guard": {"A": true, "B": true}, "subset_p10": {"A": 0.9506720777504085, "B": 0.9455902059214263, "mix": 0.949870118120737}, "eo_oof_leaky_v1": true, "eo_frozen_to_v1": true, "vlm_oof_leaky": true, "array": {"array_min": 28, "n_p… |

### 2.1 primary：各 strict fold

| fold | A | A TIoU | A TEXT | B | B TIoU | B TEXT | 影像數 |
|---|---|---|---|---|---|---|---|
| 0 | 0.9783 | 0.9689 | 1.0000 | 0.9770 | 0.9671 | 1.0000 | 428 |
| 1 | 0.9827 | 0.9753 | 1.0000 | 0.9779 | 0.9684 | 1.0000 | 412 |
| 2 | 0.9824 | 0.9749 | 1.0000 | 0.7510 | 0.6443 | 1.0000 | 412 |
| 3 | 0.9834 | 0.9763 | 1.0000 | 0.9806 | 0.9722 | 1.0000 | 434 |
| 4 | 0.9617 | 0.9454 | 1.0000 | 0.9559 | 0.9371 | 1.0000 | 406 |

### 2.2 high_prec：各 strict fold

| fold | A | A TIoU | A TEXT | B | B TIoU | B TEXT | 影像數 |
|---|---|---|---|---|---|---|---|
| 0 | 0.9764 | 0.9663 | 1.0000 | 0.9770 | 0.9671 | 1.0000 | 428 |
| 1 | 0.9827 | 0.9753 | 1.0000 | 0.9779 | 0.9684 | 1.0000 | 412 |
| 2 | 0.9748 | 0.9640 | 1.0000 | 0.9765 | 0.9664 | 1.0000 | 412 |
| 3 | 0.9825 | 0.9750 | 1.0000 | 0.9806 | 0.9722 | 1.0000 | 434 |
| 4 | 0.9221 | 0.8887 | 1.0000 | 0.9375 | 0.9106 | 1.0000 | 406 |

### 2.3 cliff_safe：各 strict fold

| fold | A | A TIoU | A TEXT | B | B TIoU | B TEXT | 影像數 |
|---|---|---|---|---|---|---|---|
| 0 | 0.9783 | 0.9690 | 1.0000 | 0.9679 | 0.9542 | 1.0000 | 428 |
| 1 | 0.9732 | 0.9617 | 1.0000 | 0.9442 | 0.9203 | 1.0000 | 412 |
| 2 | 0.9499 | 0.9284 | 1.0000 | 0.7509 | 0.6441 | 1.0000 | 412 |
| 3 | 0.9794 | 0.9706 | 1.0000 | 0.9806 | 0.9722 | 1.0000 | 434 |
| 4 | 0.9489 | 0.9270 | 1.0000 | 0.9454 | 0.9220 | 1.0000 | 406 |

### primary：各 group（無異常 GT 的 group 文字分數為 0，請看 TIoU）

| group | A TIoU | F1 panel | F1 hotspot | F1 crack | B_all TIoU | 影像數 |
|---|---|---|---|---|---|---|
| G01 | 0.9005 | 0.9663 | 0.7952 | 0.9402 | 0.8667 | 576 |
| G02 | 0.9413 | 0.9408 | 0.9419 | 0.0000 | 0.9372 | 394 |
| G03 | 0.9535 | 0.9496 | 0.9573 | 0.0000 | 0.9112 | 46 |
| G04 | 0.9864 | 0.9846 | 0.9824 | 0.9921 | 0.9765 | 610 |
| G05 | 0.9561 | 0.9561 | 0.0000 | 0.0000 | 0.9487 | 22 |
| G06 | 0.9589 | 0.9589 | 0.0000 | 0.0000 | 0.9577 | 8 |
| G07 | 0.9771 | 0.9769 | 0.0000 | 0.9772 | 0.9748 | 116 |
| G08 | 0.9472 | 0.9472 | 0.0000 | 0.0000 | 0.9464 | 14 |
| G09 | 0.9291 | 0.9291 | 0.0000 | 0.0000 | 0.9313 | 36 |
| G10 | 0.9716 | 0.9716 | 0.0000 | 0.0000 | 0.9654 | 144 |
| G11 | 0.9638 | 0.9638 | 0.0000 | 0.0000 | 0.4795 | 80 |
| G12 | 0.9429 | 0.9429 | 0.0000 | 0.0000 | 0.4698 | 46 |

## 3. 定位殘差分類（v1 `residual_job`；v2 primary 與繼承的 v1 OOF 預測並列）

同一組 2092 張訓練影像、原圖視角。loss = 該類別流失的 recall（或 precision）量之和。IR 兩邊的 fold 不同（v1 洩漏 folds 對 v2 strict folds），不是同條件比較。

### recall 側（每個 GT）

| mod:class | 類別 | v1 n | v1 loss | v2 n | v2 loss | v2 − v1 |
|---|---|---|---|---|---|---|
| EO:crack | corner_offset | 352 | 3.2981 | 352 | 3.1132 | -0.1849 |
| EO:solar_panel | corner_offset | 28918 | 1475.4409 | 28941 | 1453.4513 | -21.9895 |
| EO:solar_panel | merged_dense | 372 | 170.9746 | 374 | 172.1151 | 1.1405 |
| EO:solar_panel | missed_dense_small | 3 | 3.0000 | 3 | 3.0000 | 0.0000 |
| EO:solar_panel | over_split | 11 | 3.6856 | 11 | 3.8777 | 0.1921 |
| EO:solar_panel | over_split_dense | 242 | 41.7523 | 218 | 38.4510 | -3.3013 |
| EO:solar_panel | poor_overlap | 2 | 1.0302 | 1 | 0.5274 | -0.5027 |
| EO:solar_panel | wrong_class | 5 | 5.0000 | 5 | 5.0000 | 0.0000 |
| IR:hotspot | corner_offset | 433 | 19.8807 | 343 | 14.0533 | -5.8274 |
| IR:hotspot | missed_dense_small | 5 | 5.0000 | 4 | 4.0000 | -1.0000 |
| IR:hotspot | missed_large | 1 | 1.0000 | 0 | 0.0000 | -1.0000 |
| IR:hotspot | poor_overlap_dense | 0 | 0.0000 | 1 | 0.5781 | 0.5781 |
| IR:hotspot | wrong_class | 5 | 5.0000 | 1 | 1.0000 | -4.0000 |
| IR:solar_panel | corner_offset | 25891 | 1871.4454 | 22019 | 1267.5730 | -603.8724 |
| IR:solar_panel | merged | 3 | 3.0000 | 5 | 4.1010 | 1.1010 |
| IR:solar_panel | merged_dense | 238 | 125.2556 | 377 | 198.5523 | 73.2968 |
| IR:solar_panel | missed_dense_small | 3 | 3.0000 | 7 | 7.0000 | 4.0000 |
| IR:solar_panel | over_split_dense | 116 | 24.7525 | 56 | 10.6894 | -14.0632 |
| IR:solar_panel | poor_overlap_dense | 4 | 2.4148 | 5 | 3.1841 | 0.7693 |
| IR:solar_panel | wrong_class | 2 | 2.0000 | 1 | 1.0000 | -1.0000 |

### precision 側（每個預測）

| mod:class | 類別 | v1 n | v1 loss | v2 n | v2 loss | v2 − v1 |
|---|---|---|---|---|---|---|
| EO:crack | fp_wrong_class | 4 | 4.0000 | 4 | 4.0000 | 0.0000 |
| EO:crack | offset | 352 | 2.6738 | 352 | 2.4051 | -0.2687 |
| EO:solar_panel | duplicate | 7 | 7.0000 | 7 | 7.0000 | 0.0000 |
| EO:solar_panel | merged_over_gts | 288 | 176.2827 | 275 | 169.6279 | -6.6549 |
| EO:solar_panel | offset | 29071 | 1328.5775 | 29081 | 1275.8548 | -52.7226 |
| IR:hotspot | fp_wrong_class | 6 | 6.0000 | 4 | 4.0000 | -2.0000 |
| IR:hotspot | offset | 433 | 16.5531 | 344 | 11.8991 | -4.6539 |
| IR:solar_panel | duplicate | 8 | 8.0000 | 3 | 3.0000 | -5.0000 |
| IR:solar_panel | fp_wrong_class | 2 | 2.0000 | 1 | 1.0000 | -1.0000 |
| IR:solar_panel | merged_over_gts | 153 | 101.0132 | 191 | 136.1553 | 35.1421 |
| IR:solar_panel | offset | 25985 | 1485.3814 | 22085 | 1014.1753 | -471.2061 |

遮罩 IoU（預測聯集對非黑遮罩）平均：v1 0.9768，v2 0.9815。

## 4. 幾何：角點誤差與面積比（驗收 4）

對每個有主導預測（同類別、交集最大、IoU >= 0.5）的 GT 四邊形：`corner_px` = 循環對齊後四角平均距離，`area_ratio` = 預測面積 / GT 面積。

| mod:class | GT | v1 配對 | v2 配對 | v1 corner_px | v2 corner_px | v1 p90 | v2 p90 | v1 area_ratio | v2 area_ratio |
|---|---|---|---|---|---|---|---|---|---|
| EO:crack | 352 | 349 | 349 | 1.0716 | 1.0175 | 1.8863 | 1.6846 | 1.0042 | 1.0029 |
| EO:solar_panel | 29553 | 29056 | 29048 | 1.3355 | 1.3000 | 2.3656 | 2.3757 | 1.0187 | 1.0155 |
| IR:hotspot | 444 | 429 | 434 | 1.2763 | 0.8151 | 2.2772 | 2.2891 | 1.0242 | 1.0158 |
| IR:solar_panel | 26257 | 25869 | 25762 | 0.9405 | 0.8231 | 1.8219 | 1.7816 | 1.0254 | 1.0176 |

| mod | corner_offset loss v1 | v2 | corner_px v1 | v2 | 判定 | geom_src | geom_allowed | 備註 |
|---|---|---|---|---|---|---|---|---|
| EO | 1478.7390 | 1456.5645 | 1.3324 | 1.2966 | PASS | consensus | ["mean", "consensus"] |  |
| IR | 1891.3261 | 1281.6263 | 0.9460 | 0.8229 | PASS | consensus | ["mean", "consensus"] | different folds (v1 leaky folds vs v2 strict folds): not like-for-like |

### EO corner consensus（`consensus_EO.json`）

| 欄位 | 值 |
|---|---|
| geom_src | consensus |
| geom_allowed | ["mean", "consensus"] |
| mean_r_v1_mean | 0.9450 |
| mean_r_default | 0.9475 |
| mean_r_best | 0.9475 |
| corner_px_default | 1.7932 |
| corner_px_best | 1.7932 |
| n | 29803 |
| params | {"rep_per_source": true, "weight_pow": 1.0, "arch_w": {"seg": 1.0, "obb": 1.0, "obbg": 1.0}, "trim_k": 2.5, "trim_max_frac": 0.4, "min_n_trim": 3, "tau_floor_px": 0.35, "tau_floor_rel": 0.004, "min_i… |
| warnings | [] |
| proxy.oof | {"n_images": 1046, "n_candidates": 30772, "n_clean": 15228, "iou_poly_vs_mean": {"p1": 0.93711, "p5": 0.97412, "p50": 0.99273}, "trim_share": 0.82744, "iou": {"mean": 0.96474, "consensus": 0.96584, "edge": 0.95136}, "corner_px": {"mean": 1.7187, "consensus": 1.6734, "edge": 2.0552}} |
| proxy.test | {"n_images": 696, "n_candidates": 43516, "n_clean": 3226, "iou_poly_vs_mean": {"p1": 0.92256, "p5": 0.96598, "p50": 0.99935}, "trim_share": 0.48805, "iou": {"mean": 0.97471, "consensus": 0.97742, "edge": 0.97102}, "corner_px": {"mean": 2.5479, "consensus": 1.9672, "edge": 2.1206}} |

### IR corner consensus（`consensus_IR.json`）

| 欄位 | 值 |
|---|---|
| geom_src | consensus |
| geom_allowed | ["mean", "consensus"] |
| mean_r_v1_mean | 0.9244 |
| mean_r_default | 0.9262 |
| mean_r_best | 0.9284 |
| corner_px_default | 1.3000 |
| corner_px_best | 1.3197 |
| n | 26594 |
| params | {"rep_per_source": true, "weight_pow": 2.0, "arch_w": {"seg": 1.0, "obb": 1.0, "obbg": 1.0}, "trim_k": 1.5, "trim_max_frac": 0.4, "min_n_trim": 3, "tau_floor_px": 0.35, "tau_floor_rel": 0.004, "min_i… |
| warnings | ["geom_direction_mismatch: consensus OOF mean r +0.00403 vs poly_mean but test proxy IoU -0.00040 (OOF proxy 0.00015999999999993797)"] |
| proxy.oof | {"n_images": 1046, "n_candidates": 28406, "n_clean": 8336, "iou_poly_vs_mean": {"p1": 0.93094, "p5": 0.96154, "p50": 0.98642}, "trim_share": 0.93213, "iou": {"mean": 0.92364, "consensus": 0.9238, "edge": 0.8981}, "corner_px": {"mean": 1.6036, "consensus": 1.849, "edge": 2.0451}} |
| proxy.test | {"n_images": 696, "n_candidates": 31103, "n_clean": 2260, "iou_poly_vs_mean": {"p1": 0.92597, "p5": 0.97061, "p50": 0.99304}, "trim_share": 0.93213, "iou": {"mean": 0.94912, "consensus": 0.94872, "edge": 0.94313}, "corner_px": {"mean": 2.244, "consensus": 2.4075, "edge": 2.4094}} |

## 5. 各 domain 的決策參數（融合權重、gate、rescue、幾何來源）

### primary

| 參數 | EO | IR_gray | IR_pseudo |
|---|---|---|---|
| geom_src | consensus | consensus | consensus |
| w_seg | - | 0.6500 | 0.2000 |
| w_obb | - | 0.5000 | 0.3000 |
| w_obbg | - | 0.3500 | 0.5000 |
| w_vis | - | 1.0000 | 0.4500 |
| w_cls | - | 0.4000 | 0.0500 |
| w_u3 | - | 0.7000 | 0.3500 |
| w_tab | - | 0.8000 | 0.4000 |
| t_anom | 0.5800 | 0.4400 | 0.3200 |
| t_keep | 0.5000 | 0.5600 | 0.2900 |
| t_mask | 0.6500 | 0.0000 | 0.7000 |
| gate | 否 | 是 | 是 |
| g_k | - | 3 | 3 |
| g_t_det | - | 0.5000 | 0.5000 |
| g_u | - | 0.9950 | 0.9950 |
| rescue | 否 | 否 | 否 |
| r_z | - | 8.0000 | 8.0000 |
| r_d95n | - | 0.7500 | 0.7500 |
| r_u | - | 0.9800 | 0.9800 |
| r_rank | - | 2 | 2 |
| r_det | - | 0.0000 | 0.0000 |
| snap | 是 | 是 | 是 |
| snap_span | 0.9000 | 0.9000 | 0.9000 |
| snap_cov | 0.6000 | 0.6400 | 0.8000 |
| snap_min_iou | 0.5500 | 0.7000 | 0.5500 |
| snap_dil | 1.0000 | 3.0000 | 2.0000 |
| snap_other | 0.0300 | 0.0600 | 0.0300 |
| off_px | -0.1000 | 0.0000 | -0.3000 |
| off_rel | 0.0000 | 0.0000 | 0.0075 |
| off_mask_px | 0.3000 | 0.0000 | -0.1000 |

### high_prec

| 參數 | EO | IR_gray | IR_pseudo |
|---|---|---|---|
| geom_src | consensus | consensus | consensus |
| w_seg | - | 0.6500 | 0.2000 |
| w_obb | - | 0.5000 | 0.3000 |
| w_obbg | - | 0.3500 | 0.5000 |
| w_vis | - | 1.0000 | 0.4500 |
| w_cls | - | 0.4000 | 0.0500 |
| w_u3 | - | 0.7000 | 0.3500 |
| w_tab | - | 0.8000 | 0.4000 |
| t_anom | 0.5800 | 0.7000 | 0.4200 |
| t_keep | 0.5000 | 0.5600 | 0.2900 |
| t_mask | 0.6500 | 0.0000 | 0.7000 |
| gate | 否 | 否 | 否 |
| g_k | - | 3 | 3 |
| g_t_det | - | 0.5000 | 0.5000 |
| g_u | - | 0.9950 | 0.9950 |
| rescue | 否 | 否 | 否 |
| r_z | - | 8.0000 | 8.0000 |
| r_d95n | - | 0.7500 | 0.7500 |
| r_u | - | 0.9800 | 0.9800 |
| r_rank | - | 2 | 2 |
| r_det | - | 0.0000 | 0.0000 |
| snap | 是 | 是 | 是 |
| snap_span | 0.9000 | 0.9000 | 0.9000 |
| snap_cov | 0.6000 | 0.6400 | 0.8000 |
| snap_min_iou | 0.5500 | 0.7000 | 0.5500 |
| snap_dil | 1.0000 | 3.0000 | 2.0000 |
| snap_other | 0.0300 | 0.0600 | 0.0300 |
| off_px | -0.1000 | 0.0000 | -0.3000 |
| off_rel | 0.0000 | 0.0000 | 0.0075 |
| off_mask_px | 0.3000 | 0.0000 | -0.1000 |

### cliff_safe

| 參數 | EO | IR_gray | IR_pseudo |
|---|---|---|---|
| geom_src | consensus | consensus | consensus |
| w_seg | - | 0.6500 | 0.2000 |
| w_obb | - | 0.5000 | 0.3000 |
| w_obbg | - | 0.3500 | 0.5000 |
| w_vis | - | 1.0000 | 0.4500 |
| w_cls | - | 0.4000 | 0.0500 |
| w_u3 | - | 0.7000 | 0.3500 |
| w_tab | - | 0.8000 | 0.4000 |
| t_anom | 0.5800 | 0.2000 | 0.2600 |
| t_keep | 0.5000 | 0.5600 | 0.2900 |
| t_mask | 0.6500 | 0.0000 | 0.7000 |
| gate | 否 | 是 | 是 |
| g_k | - | 3 | 3 |
| g_t_det | - | 0.5000 | 0.5000 |
| g_u | - | 0.9950 | 0.9950 |
| rescue | 否 | 是 | 是 |
| r_z | - | 12.0000 | 4.0000 |
| r_d95n | - | 0.7500 | 0.7500 |
| r_u | - | 0.9800 | 0.9900 |
| r_rank | - | 1 | 2 |
| r_det | - | 0.0500 | 0.0000 |
| snap | 是 | 是 | 是 |
| snap_span | 0.9000 | 0.9000 | 0.9000 |
| snap_cov | 0.6000 | 0.6400 | 0.8000 |
| snap_min_iou | 0.5500 | 0.7000 | 0.5500 |
| snap_dil | 1.0000 | 3.0000 | 2.0000 |
| snap_other | 0.0300 | 0.0600 | 0.0300 |
| off_px | -0.1000 | 0.0000 | -0.3000 |
| off_rel | 0.0000 | 0.0000 | 0.0075 |
| off_mask_px | 0.3000 | 0.0000 | -0.1000 |

## 6. 消融（`diagnostics/stage5_v2_search.json`；no gate / no rescue / snap off / geom_src / 僅偵測器 / 僅分類器）

`delta` = 該消融的 domain 目標值減去 primary（`full`）的目標值；負值代表該元件有貢獻。

#### ablation / EO

| id | desc | objective | delta | which | guard_ok | mix | F1_c | n_pred | subset_p10 |
|---|---|---|---|---|---|---|---|---|---|
| full | primary parameters | 0.9754 | 0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9468898875773865, "crack": 0.986560695405… | {"solar_panel": 29363, "hotspot": 0, "crack": 356} | 0.9696 |
| geom_mean | geometry source mean (poly_mean) instead of consensus | 0.9752 | -0.0002 | A | 是 | 0.9730 | {"solar_panel": 0.9459209258311528, "crack": 0.986351506775… | {"solar_panel": 29366, "hotspot": 0, "crack": 356} | 0.9692 |
| geom_edge | geometry source edge (poly_er) instead of consensus | 0.9731 | -0.0023 | A | 是 | 0.9707 | {"solar_panel": 0.9296512075878343, "crack": 0.985763380888… | {"solar_panel": 29365, "hotspot": 0, "crack": 356} | 0.9668 |
| snap_off | mask snapping toggled | 0.9734 | -0.0020 | A | 是 | 0.9711 | {"solar_panel": 0.9471743314267388, "crack": 0.977803262823… | {"solar_panel": 29363, "hotspot": 0, "crack": 356} | 0.9678 |
| keep_off | no score threshold (every candidate kept) | 0.9753 | -0.0001 | A | 是 | 0.9730 | {"solar_panel": 0.9462719707397759, "crack": 0.986560695405… | {"solar_panel": 29403, "hotspot": 0, "crack": 356} | 0.9695 |
| mask_filter_off | black-background (mask_frac) filter off | 0.9754 | -0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9467191404185261, "crack": 0.986560695405… | {"solar_panel": 29374, "hotspot": 0, "crack": 356} | 0.9695 |
| dedup_off | polygon NMS + union-cover suppression off | 0.9751 | -0.0003 | A | 是 | 0.9728 | {"solar_panel": 0.944703794462022, "crack": 0.9865606954058… | {"solar_panel": 29548, "hotspot": 0, "crack": 356} | 0.9692 |
| recover_off | uncovered-foreground recovery off | 0.9754 | -0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.946864698707518, "crack": 0.9865606954058… | {"solar_panel": 29361, "hotspot": 0, "crack": 356} | 0.9695 |
| dilate_off | outward dilation off | 0.9750 | -0.0004 | A | 是 | 0.9727 | {"solar_panel": 0.9456599959426256, "crack": 0.985413241913… | {"solar_panel": 29363, "hotspot": 0, "crack": 356} | 0.9691 |
| mutex_off | mutual exclusion off | 0.9747 | -0.0007 | A | 是 | 0.9724 | {"solar_panel": 0.9413738835658985, "crack": 0.986560695405… | {"solar_panel": 29719, "hotspot": 0, "crack": 356} | 0.9692 |

#### ablation / IR_gray

| id | desc | objective | delta | which | guard_ok | mix | F1_c | n_pred | subset_p10 |
|---|---|---|---|---|---|---|---|---|---|
| full | primary parameters | 0.9754 | 0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9494027516285793, "hotspot": 0.9599296228… | {"solar_panel": 26066, "hotspot": 443, "crack": 0} | 0.9696 |
| geom_mean | geometry source mean (poly_mean) instead of consensus | 0.9755 | 0.0001 | A | 是 | 0.9732 | {"solar_panel": 0.9472055350081819, "hotspot": 0.9613426300… | {"solar_panel": 26066, "hotspot": 443, "crack": 0} | 0.9693 |
| geom_edge | geometry source edge (poly_er) instead of consensus | 0.9711 | -0.0043 | A | 是 | 0.9701 | {"solar_panel": 0.9323614509115986, "hotspot": 0.9496782837… | {"solar_panel": 26062, "hotspot": 443, "crack": 0} | 0.9643 |
| snap_off | mask snapping toggled | 0.9684 | -0.0070 | A | 是 | 0.9681 | {"solar_panel": 0.9308255384381267, "hotspot": 0.9385849366… | {"solar_panel": 26065, "hotspot": 443, "crack": 0} | 0.9620 |
| keep_off | no score threshold (every candidate kept) | 0.9728 | -0.0026 | A | 是 | 0.9713 | {"solar_panel": 0.9302128344540496, "hotspot": 0.9578978503… | {"solar_panel": 27210, "hotspot": 445, "crack": 0} | 0.9660 |
| mask_filter_off | black-background (mask_frac) filter off | 0.9754 | 0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9494027516285793, "hotspot": 0.9599296228… | {"solar_panel": 26066, "hotspot": 443, "crack": 0} | 0.9696 |
| dedup_off | polygon NMS + union-cover suppression off | 0.9755 | 0.0001 | A | 是 | 0.9732 | {"solar_panel": 0.9491144545281088, "hotspot": 0.9604193356… | {"solar_panel": 26109, "hotspot": 445, "crack": 0} | 0.9697 |
| recover_off | uncovered-foreground recovery off | 0.9754 | -0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9493435930129825, "hotspot": 0.9599296228… | {"solar_panel": 26059, "hotspot": 443, "crack": 0} | 0.9695 |
| dilate_off | outward dilation off | 0.9754 | 0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9494027516285793, "hotspot": 0.9599296228… | {"solar_panel": 26066, "hotspot": 443, "crack": 0} | 0.9696 |
| mutex_off | mutual exclusion off | 0.9745 | -0.0009 | A | 是 | 0.9725 | {"solar_panel": 0.94163319244348, "hotspot": 0.959929622880… | {"solar_panel": 26510, "hotspot": 443, "crack": 0} | 0.9689 |
| gate_off | anti-veto gate toggled | 0.9754 | 0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9494027516285793, "hotspot": 0.9599296228… | {"solar_panel": 26066, "hotspot": 443, "crack": 0} | 0.9696 |
| rescue_on | dual-condition rescue toggled (stored grid point) | 0.9577 | -0.0177 | A | 是 | 0.9605 | {"solar_panel": 0.9479924760916436, "hotspot": 0.8846050972… | {"solar_panel": 25988, "hotspot": 521, "crack": 0} | 0.9404 |
| gate_rescue_off | no gate and no rescue (threshold on s_fuse only) | 0.9754 | 0.0000 | A | 是 | 0.9731 | {"solar_panel": 0.9494027516285793, "hotspot": 0.9599296228… | {"solar_panel": 26066, "hotspot": 443, "crack": 0} | 0.9696 |
| detector_only | fusion of the three localisers only (no classifier, no ther… | 0.9620 | -0.0134 | A | 是 | 0.9636 | {"solar_panel": 0.9484767532511325, "hotspot": 0.9029288848… | {"solar_panel": 26119, "hotspot": 391, "crack": 0} | 0.9473 |
| classifier_only | fusion of the Stage-3 classifier outputs only | 0.9733 | -0.0021 | A | 是 | 0.9716 | {"solar_panel": 0.9493003534134415, "hotspot": 0.9510893667… | {"solar_panel": 26065, "hotspot": 448, "crack": 0} | 0.9669 |
| no_u3 | thermal_v3 level removed from the fusion | 0.9722 | -0.0032 | A | 是 | 0.9708 | {"solar_panel": 0.9491670523145411, "hotspot": 0.9462555505… | {"solar_panel": 26080, "hotspot": 429, "crack": 0} | 0.9643 |
| u3_only | thermal_v3 level alone as anomaly score | 0.7294 | -0.2460 | A | 是 | 0.7978 | {"solar_panel": 0.5682590300349765, "hotspot": 0.0537055447… | {"solar_panel": 11180, "hotspot": 15554, "crack": 0} | 0.7227 |
| equal_fusion | equal weights on every available signal | 0.9735 | -0.0019 | A | 是 | 0.9717 | {"solar_panel": 0.9492574704918136, "hotspot": 0.9517119856… | {"solar_panel": 26075, "hotspot": 434, "crack": 0} | 0.9662 |

#### ablation / IR_pseudo

| id | desc | objective | delta | which | guard_ok | mix | F1_c | n_pred | subset_p10 |
|---|---|---|---|---|---|---|---|---|---|
| full | primary parameters | 0.9675 | 0.0000 | B | 是 | 0.9731 | {"solar_panel": 0.945706833973201, "hotspot": 0.92684195978… | {"solar_panel": 26137, "hotspot": 459, "crack": 0} | 0.9600 |
| geom_mean | geometry source mean (poly_mean) instead of consensus | 0.9672 | -0.0003 | B | 是 | 0.9731 | {"solar_panel": 0.9433430146360885, "hotspot": 0.9282277727… | {"solar_panel": 26143, "hotspot": 459, "crack": 0} | 0.9591 |
| geom_edge | geometry source edge (poly_er) instead of consensus | 0.9614 | -0.0061 | B | 是 | 0.9714 | {"solar_panel": 0.9326124226071977, "hotspot": 0.9198034333… | {"solar_panel": 26131, "hotspot": 459, "crack": 0} | 0.9536 |
| snap_off | mask snapping toggled | 0.9626 | -0.0049 | B | 是 | 0.9717 | {"solar_panel": 0.9283526382334899, "hotspot": 0.9084605264… | {"solar_panel": 26140, "hotspot": 459, "crack": 0} | 0.9524 |
| keep_off | no score threshold (every candidate kept) | 0.9674 | -0.0001 | B | 是 | 0.9731 | {"solar_panel": 0.9449687688541571, "hotspot": 0.9268419597… | {"solar_panel": 26179, "hotspot": 459, "crack": 0} | 0.9599 |
| mask_filter_off | black-background (mask_frac) filter off | 0.9664 | -0.0011 | B | 是 | 0.9728 | {"solar_panel": 0.9456395477533683, "hotspot": 0.9248001766… | {"solar_panel": 26143, "hotspot": 461, "crack": 0} | 0.9582 |
| dedup_off | polygon NMS + union-cover suppression off | 0.9660 | -0.0015 | B | 是 | 0.9727 | {"solar_panel": 0.9402867680701072, "hotspot": 0.9253823245… | {"solar_panel": 26479, "hotspot": 460, "crack": 0} | 0.9577 |
| recover_off | uncovered-foreground recovery off | 0.9675 | -0.0000 | B | 是 | 0.9731 | {"solar_panel": 0.9455621682679157, "hotspot": 0.9268419597… | {"solar_panel": 26126, "hotspot": 459, "crack": 0} | 0.9600 |
| dilate_off | outward dilation off | 0.9679 | 0.0004 | B | 是 | 0.9732 | {"solar_panel": 0.9510110423153013, "hotspot": 0.9377570393… | {"solar_panel": 26137, "hotspot": 459, "crack": 0} | 0.9606 |
| mutex_off | mutual exclusion off | 0.9671 | -0.0004 | B | 是 | 0.9730 | {"solar_panel": 0.9383706433592197, "hotspot": 0.9268419597… | {"solar_panel": 26597, "hotspot": 459, "crack": 0} | 0.9596 |
| gate_off | anti-veto gate toggled | 0.9675 | 0.0000 | B | 是 | 0.9731 | {"solar_panel": 0.945706833973201, "hotspot": 0.92684195978… | {"solar_panel": 26137, "hotspot": 459, "crack": 0} | 0.9600 |
| rescue_on | dual-condition rescue toggled (stored grid point) | 0.9636 | -0.0039 | B | 是 | 0.9720 | {"solar_panel": 0.9448204144957789, "hotspot": 0.8802022917… | {"solar_panel": 26089, "hotspot": 507, "crack": 0} | 0.9552 |
| gate_rescue_off | no gate and no rescue (threshold on s_fuse only) | 0.9675 | 0.0000 | B | 是 | 0.9731 | {"solar_panel": 0.945706833973201, "hotspot": 0.92684195978… | {"solar_panel": 26137, "hotspot": 459, "crack": 0} | 0.9600 |
| detector_only | fusion of the three localisers only (no classifier, no ther… | 0.9453 | -0.0222 | B | 是 | 0.9667 | {"solar_panel": 0.9452068619246026, "hotspot": 0.8948559027… | {"solar_panel": 26195, "hotspot": 402, "crack": 0} | 0.9215 |
| classifier_only | fusion of the Stage-3 classifier outputs only | 0.9652 | -0.0023 | B | 是 | 0.9725 | {"solar_panel": 0.9456720896510886, "hotspot": 0.9247663429… | {"solar_panel": 26133, "hotspot": 463, "crack": 0} | 0.9581 |
| no_u3 | thermal_v3 level removed from the fusion | 0.9604 | -0.0071 | B | 是 | 0.9711 | {"solar_panel": 0.9455885643574564, "hotspot": 0.9193862507… | {"solar_panel": 26170, "hotspot": 427, "crack": 0} | 0.9476 |
| u3_only | thermal_v3 level alone as anomaly score | 0.7225 | -0.2450 | B | 是 | 0.9027 | {"solar_panel": 0.44727619659445406, "hotspot": 0.045096846… | {"solar_panel": 8153, "hotspot": 18457, "crack": 0} | 0.7167 |
| equal_fusion | equal weights on every available signal | 0.9647 | -0.0028 | B | 是 | 0.9723 | {"solar_panel": 0.9456484961434556, "hotspot": 0.9239520330… | {"solar_panel": 26142, "hotspot": 455, "crack": 0} | 0.9572 |

### search.gate

#### gate / IR_gray

| 欄位 | 值 |
|---|---|
| objective_gate_off | 0.9754 |
| best_grid_objective | 0.9754 |
| pick | {"g_k": 3, "g_t_det": 0.5, "g_u": 0.995, "objective": 0.9753981983339377, "guard_ok": true, "n_pred_hotspot": 443, "matched": 438, "P_hotspot": 0.96411, "R_hotspot": 0.95579} |
| gate | 是 |
| n_within_tie_tol | 32 |
| tie_tol | 0.0001 |
| why | gate on: objective within select_tol of gate off |

`table`：

| g_k | g_t_det | g_u | objective | guard_ok | n_pred_hotspot | matched | P_hotspot | R_hotspot |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.1500 | 0.9000 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.1500 | 0.9500 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.1500 | 0.9800 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.1500 | 0.9950 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.2500 | 0.9000 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.2500 | 0.9500 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.2500 | 0.9800 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.2500 | 0.9950 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.3500 | 0.9000 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.3500 | 0.9500 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.3500 | 0.9800 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.3500 | 0.9950 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.5000 | 0.9000 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.5000 | 0.9500 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.5000 | 0.9800 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 2 | 0.5000 | 0.9950 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 3 | 0.1500 | 0.9000 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 3 | 0.1500 | 0.9500 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 3 | 0.1500 | 0.9800 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |
| 3 | 0.1500 | 0.9950 | 0.9754 | 是 | 443 | 438 | 0.9641 | 0.9558 |

（共 32 列，只列 objective 最高的 20 列。）

#### gate / IR_pseudo

| 欄位 | 值 |
|---|---|
| objective_gate_off | 0.9675 |
| best_grid_objective | 0.9675 |
| pick | {"g_k": 3, "g_t_det": 0.5, "g_u": 0.995, "objective": 0.9674967881620256, "guard_ok": true, "n_pred_hotspot": 459, "matched": 435, "P_hotspot": 0.95039, "R_hotspot": 0.90775} |
| gate | 是 |
| n_within_tie_tol | 28 |
| tie_tol | 0.0001 |
| why | gate on: objective within select_tol of gate off |

`table`：

| g_k | g_t_det | g_u | objective | guard_ok | n_pred_hotspot | matched | P_hotspot | R_hotspot |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.1500 | 0.9800 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.1500 | 0.9950 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.2500 | 0.9800 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.2500 | 0.9950 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.3500 | 0.9000 | 0.9675 | 是 | 460 | 435 | 0.9504 | 0.9077 |
| 2 | 0.3500 | 0.9500 | 0.9675 | 是 | 460 | 435 | 0.9504 | 0.9077 |
| 2 | 0.3500 | 0.9800 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.3500 | 0.9950 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.5000 | 0.9000 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.5000 | 0.9500 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.5000 | 0.9800 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 2 | 0.5000 | 0.9950 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.1500 | 0.9000 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.1500 | 0.9500 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.1500 | 0.9800 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.1500 | 0.9950 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.2500 | 0.9000 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.2500 | 0.9500 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.2500 | 0.9800 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |
| 3 | 0.2500 | 0.9950 | 0.9675 | 是 | 459 | 435 | 0.9504 | 0.9077 |

（共 32 列，只列 objective 最高的 20 列。）

### search.rescue

#### rescue / IR_gray

| 欄位 | 值 |
|---|---|
| base | {"objective": 0.9753981983339377, "subset_p10": 0.9695502188195634, "matched": 438, "recall": 0.9557850537039614, "n_pred": 443, "guard_ok": true} |
| n_grid | 432 |
| accept | both |
| best | {"r_z": 8.0, "r_d95n": 0.5, "r_u": 0.98, "r_rank": 1, "r_det": 0.02, "r_min_nb": 3, "objective": 0.974654177817809, "guard_ok": true, "matched": 439, "recall": 0.957991023728593, "precision": 0.9555494466779182, "n_pred": 448} |
| primary | {"enabled": false, "setting": null, "checked": [], "why": "no grid point improves the objective"} |

`table`：

| r_z | r_d95n | r_u | r_rank | r_det | r_min_nb | objective | guard_ok | matched | recall |
|---|---|---|---|---|---|---|---|---|---|
| 8.0000 | 0.5000 | 0.9800 | 1 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.5000 | 0.9800 | 1 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.5000 | 0.9800 | 2 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.5000 | 0.9800 | 2 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.5000 | 0.9800 | 3 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.5000 | 0.9800 | 3 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.7500 | 0.9800 | 1 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.7500 | 0.9800 | 1 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.7500 | 0.9800 | 2 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.7500 | 0.9800 | 2 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.7500 | 0.9800 | 3 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 8.0000 | 0.7500 | 0.9800 | 3 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.5000 | 0.9800 | 1 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.5000 | 0.9800 | 1 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.5000 | 0.9800 | 2 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.5000 | 0.9800 | 2 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.5000 | 0.9800 | 3 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.5000 | 0.9800 | 3 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.7500 | 0.9800 | 1 | 0.0200 | 3 | 0.9747 | 是 | 439 | 0.9580 |
| 12.0000 | 0.7500 | 0.9800 | 1 | 0.0500 | 3 | 0.9747 | 是 | 439 | 0.9580 |

（共 432 列，只列 objective 最高的 20 列。）

#### rescue / IR_pseudo

| 欄位 | 值 |
|---|---|
| base | {"objective": 0.9674967881620256, "subset_p10": 0.9599931977461047, "matched": 435, "recall": 0.9077487229236708, "n_pred": 459, "guard_ok": true} |
| n_grid | 432 |
| accept | both |
| best | {"r_z": 12.0, "r_d95n": 1.5, "r_u": 0.99, "r_rank": 1, "r_det": 0.05, "r_min_nb": 3, "objective": 0.9674967881620256, "guard_ok": true, "matched": 435, "recall": 0.9077487229236708, "precision": 0.9503872684547542, "n_pred": 462} |
| primary | {"enabled": false, "setting": null, "checked": [], "why": "no grid point improves the objective"} |

`table`：

| r_z | r_d95n | r_u | r_rank | r_det | r_min_nb | objective | guard_ok | matched | recall |
|---|---|---|---|---|---|---|---|---|---|
| 12.0000 | 0.7500 | 0.9800 | 1 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9800 | 1 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9800 | 2 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9800 | 2 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9800 | 3 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9800 | 3 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9900 | 1 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9900 | 1 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9900 | 2 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9900 | 2 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9900 | 3 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 0.7500 | 0.9900 | 3 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9800 | 1 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9800 | 1 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9800 | 2 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9800 | 2 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9800 | 3 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9800 | 3 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9900 | 1 | 0.0200 | 3 | 0.9675 | 是 | 435 | 0.9077 |
| 12.0000 | 1.0000 | 0.9900 | 1 | 0.0500 | 3 | 0.9675 | 是 | 435 | 0.9077 |

（共 432 列，只列 objective 最高的 20 列。）

### search.variants

| 欄位 | 值 |
|---|---|
| base | {"A": 0.975398, "B": 0.967497, "B_all": 0.967272, "mix": 0.973128, "A_g": 0.975398, "B_g": 0.967497, "mix_g": 0.973128, "guard_A": true, "guard_B": true, "variant": "mean3", "sum_A": {"objective": 0.9754, "F1_TIoU": 0.9649, "F1_TEXT": 1.0, "guard_ok": true, "n_images": 2092, "text_why": null, "F1_c… |
| t_anom_step | 0.0200 |
| t_anom_span | 0.4000 |
| base_hotspot_precision | {"IR_gray": 0.96411, "IR_pseudo": 0.95039} |

#### variants.high_prec / IR_gray

| 欄位 | 值 |
|---|---|
| t_anom | 0.7000 |
| t_anom_start | 0.4400 |
| feasible | 是 |
| pick | {"t_anom": 0.7, "objective": 0.96394, "guard_ok": true, "precision": 0.96927, "recall": 0.85973, "matched": 392, "n_pred": 396, "min_cause_recall": 0.75127, "subset_p10": 0.95108} |
| n_feasible_objective | 36 |
| max_rel_loss | 0.0200 |
| gate | 否 |
| rescue | 否 |
| attempt | configured |

`rejected_unstable`：

| t_anom | objective | subset_p10 |
|---|---|---|
| 0.8600 | 0.9595 | 0.9445 |
| 0.8800 | 0.9583 | 0.9427 |
| 0.9000 | 0.9567 | 0.9401 |
| 0.8200 | 0.9610 | 0.9466 |
| 0.8400 | 0.9604 | 0.9458 |
| 0.7800 | 0.9617 | 0.9478 |
| 0.8000 | 0.9614 | 0.9472 |

`table`：

| t_anom | objective | guard_ok | precision | recall | matched | n_pred | min_cause_recall |
|---|---|---|---|---|---|---|---|
| 0.4400 | 0.9754 | 是 | 0.9641 | 0.9558 | 438 | 443 | 0.9746 |
| 0.4200 | 0.9751 | 是 | 0.9619 | 0.9558 | 438 | 444 | 0.9746 |
| 0.3800 | 0.9746 | 是 | 0.9576 | 0.9558 | 438 | 446 | 0.9746 |
| 0.4000 | 0.9746 | 是 | 0.9576 | 0.9558 | 438 | 446 | 0.9746 |
| 0.4600 | 0.9742 | 是 | 0.9645 | 0.9456 | 433 | 438 | 0.9543 |
| 0.3600 | 0.9741 | 是 | 0.9534 | 0.9558 | 438 | 448 | 0.9746 |
| 0.3400 | 0.9736 | 是 | 0.9491 | 0.9558 | 438 | 450 | 0.9746 |
| 0.4800 | 0.9735 | 是 | 0.9659 | 0.9384 | 430 | 434 | 0.9442 |
| 0.3200 | 0.9734 | 是 | 0.9450 | 0.9580 | 439 | 453 | 0.9746 |
| 0.3000 | 0.9732 | 是 | 0.9429 | 0.9580 | 439 | 454 | 0.9746 |
| 0.5000 | 0.9730 | 是 | 0.9657 | 0.9339 | 428 | 432 | 0.9340 |
| 0.2800 | 0.9727 | 是 | 0.9388 | 0.9580 | 439 | 456 | 0.9746 |
| 0.5200 | 0.9725 | 是 | 0.9659 | 0.9297 | 426 | 430 | 0.9239 |
| 0.5400 | 0.9717 | 是 | 0.9672 | 0.9225 | 422 | 426 | 0.9035 |
| 0.2600 | 0.9717 | 是 | 0.9306 | 0.9580 | 439 | 460 | 0.9746 |
| 0.5600 | 0.9706 | 是 | 0.9671 | 0.9137 | 418 | 422 | 0.8832 |
| 0.5800 | 0.9703 | 是 | 0.9670 | 0.9114 | 417 | 421 | 0.8782 |
| 0.6000 | 0.9699 | 是 | 0.9676 | 0.9077 | 415 | 419 | 0.8680 |
| 0.2400 | 0.9692 | 是 | 0.9099 | 0.9590 | 439 | 471 | 0.9746 |
| 0.6200 | 0.9686 | 是 | 0.9676 | 0.8969 | 410 | 414 | 0.8426 |

（共 47 列，只列 objective 最高的 20 列。）

`attempts`：

| attempt | gate | rescue | both_directions | feasible | n_feasible_objective | precision | precision_below_primary |
|---|---|---|---|---|---|---|---|
| configured | 否 | 否 | 是 | 是 | 36 | 0.9693 | 否 |

#### variants.high_prec / IR_pseudo

| 欄位 | 值 |
|---|---|
| t_anom | 0.4200 |
| t_anom_start | 0.3200 |
| feasible | 是 |
| pick | {"t_anom": 0.42, "objective": 0.96043, "guard_ok": true, "precision": 0.96609, "recall": 0.83958, "matched": 416, "n_pred": 427, "min_cause_recall": 0.86294, "subset_p10": 0.94758} |
| n_feasible_objective | 21 |
| rejected_unstable | [] |
| max_rel_loss | 0.0200 |
| gate | 否 |
| rescue | 否 |
| attempt | configured |

`table`：

| t_anom | objective | guard_ok | precision | recall | matched | n_pred | min_cause_recall | subset_p10 |
|---|---|---|---|---|---|---|---|---|
| 0.3200 | 0.9675 | 是 | 0.9504 | 0.9077 | 435 | 459 | 0.9594 | - |
| 0.3400 | 0.9665 | 是 | 0.9537 | 0.8967 | 433 | 452 | 0.9492 | - |
| 0.3000 | 0.9658 | 是 | 0.9354 | 0.9077 | 435 | 463 | 0.9594 | - |
| 0.3800 | 0.9655 | 是 | 0.9603 | 0.8834 | 426 | 441 | 0.9137 | - |
| 0.3600 | 0.9654 | 是 | 0.9541 | 0.8874 | 431 | 450 | 0.9391 | - |
| 0.2800 | 0.9641 | 是 | 0.9208 | 0.9077 | 435 | 467 | 0.9594 | - |
| 0.4000 | 0.9625 | 是 | 0.9605 | 0.8594 | 420 | 432 | 0.8832 | - |
| 0.2600 | 0.9615 | 是 | 0.8936 | 0.9129 | 436 | 478 | 0.9645 | - |
| 0.4200 | 0.9604 | 是 | 0.9661 | 0.8396 | 416 | 427 | 0.8629 | 0.9476 |
| 0.2400 | 0.9586 | 是 | 0.8606 | 0.9232 | 438 | 491 | 0.9677 | - |
| 0.4400 | 0.9584 | 是 | 0.9661 | 0.8249 | 413 | 424 | 0.8477 | - |
| 0.4600 | 0.9570 | 是 | 0.9657 | 0.8145 | 411 | 421 | 0.8376 | - |
| 0.4800 | 0.9563 | 是 | 0.9655 | 0.8094 | 409 | 416 | 0.8274 | - |
| 0.2200 | 0.9556 | 是 | 0.8331 | 0.9279 | 439 | 502 | 0.9746 | - |
| 0.5000 | 0.9535 | 是 | 0.9654 | 0.7897 | 405 | 411 | 0.8071 | - |
| 0.5200 | 0.9521 | 是 | 0.9657 | 0.7800 | 403 | 409 | 0.7970 | - |
| 0.5400 | 0.9515 | 是 | 0.9658 | 0.7753 | 402 | 407 | 0.7919 | - |
| 0.5600 | 0.9507 | 是 | 0.9658 | 0.7703 | 401 | 406 | 0.7868 | - |
| 0.5800 | 0.9500 | 是 | 0.9657 | 0.7653 | 400 | 405 | 0.7817 | - |
| 0.2000 | 0.9490 | 是 | 0.7816 | 0.9304 | 439 | 522 | 0.9746 | - |

（共 47 列，只列 objective 最高的 20 列。）

`attempts`：

| attempt | gate | rescue | both_directions | feasible | n_feasible_objective | precision | precision_below_primary |
|---|---|---|---|---|---|---|---|
| configured | 否 | 否 | 是 | 是 | 21 | 0.9661 | 否 |

#### variants.cliff_safe / IR_gray

| 欄位 | 值 |
|---|---|
| t_anom | 0.2000 |
| t_anom_start | 0.4400 |
| feasible | 是 |
| pick | {"t_anom": 0.2, "objective": 0.96343, "guard_ok": true, "precision": 0.86323, "recall": 0.96006, "matched": 439, "n_pred": 497, "min_cause_recall": 0.97462, "subset_p10": 0.95067} |
| n_feasible_objective | 13 |
| rejected_unstable | [] |
| max_rel_loss | 0.0200 |
| gate | 是 |
| rescue | {"r_z": 12.0, "r_d95n": 0.75, "r_u": 0.98, "r_rank": 1, "r_det": 0.05, "r_min_nb": 3} |
| rescue_point_feasible | 是 |

`table`：

| t_anom | objective | guard_ok | precision | recall | matched | n_pred | min_cause_recall | subset_p10 |
|---|---|---|---|---|---|---|---|---|
| 0.4400 | 0.9747 | 是 | 0.9556 | 0.9580 | 439 | 448 | 0.9746 | - |
| 0.4200 | 0.9744 | 是 | 0.9534 | 0.9580 | 439 | 449 | 0.9746 | - |
| 0.3800 | 0.9739 | 是 | 0.9492 | 0.9580 | 439 | 451 | 0.9746 | - |
| 0.4000 | 0.9739 | 是 | 0.9492 | 0.9580 | 439 | 451 | 0.9746 | - |
| 0.3600 | 0.9734 | 是 | 0.9450 | 0.9580 | 439 | 453 | 0.9746 | - |
| 0.3400 | 0.9732 | 是 | 0.9429 | 0.9580 | 439 | 454 | 0.9746 | - |
| 0.3200 | 0.9727 | 是 | 0.9388 | 0.9580 | 439 | 456 | 0.9746 | - |
| 0.3000 | 0.9724 | 是 | 0.9367 | 0.9580 | 439 | 457 | 0.9746 | - |
| 0.2800 | 0.9719 | 是 | 0.9326 | 0.9580 | 439 | 459 | 0.9746 | - |
| 0.2600 | 0.9709 | 是 | 0.9246 | 0.9580 | 439 | 463 | 0.9746 | - |
| 0.2400 | 0.9685 | 是 | 0.9041 | 0.9590 | 439 | 474 | 0.9746 | - |
| 0.2200 | 0.9666 | 是 | 0.8891 | 0.9590 | 439 | 482 | 0.9746 | - |
| 0.2000 | 0.9634 | 是 | 0.8632 | 0.9601 | 439 | 497 | 0.9746 | 0.9507 |
| 0.1800 | 0.9552 | 是 | 0.8013 | 0.9611 | 439 | 536 | 0.9746 | - |
| 0.1600 | 0.9405 | 是 | 0.7023 | 0.9619 | 439 | 612 | 0.9746 | - |
| 0.1400 | 0.7962 | 是 | 0.1233 | 0.9619 | 439 | 3486 | 0.9746 | - |
| 0.1200 | 0.7644 | 是 | 0.0614 | 0.9619 | 439 | 7001 | 0.9746 | - |
| 0.1000 | 0.7484 | 是 | 0.0418 | 0.9619 | 439 | 10286 | 0.9746 | - |
| 0.0800 | 0.7357 | 是 | 0.0316 | 0.9619 | 439 | 13592 | 0.9746 | - |
| 0.0600 | 0.7239 | 是 | 0.0254 | 0.9619 | 439 | 16959 | 0.9746 | - |

（共 21 列，只列 objective 最高的 20 列。）

#### variants.cliff_safe / IR_pseudo

| 欄位 | 值 |
|---|---|
| t_anom | 0.2600 |
| t_anom_start | 0.3200 |
| feasible | 是 |
| pick | {"t_anom": 0.26, "objective": 0.9565, "guard_ok": true, "precision": 0.84044, "recall": 0.92713, "matched": 439, "n_pred": 535, "min_cause_recall": 0.96774, "subset_p10": 0.94559} |
| n_feasible_objective | 6 |
| max_rel_loss | 0.0200 |
| gate | 是 |
| rescue | {"r_z": 4.0, "r_d95n": 0.75, "r_u": 0.99, "r_rank": 2, "r_det": 0.0, "r_min_nb": 3} |
| rescue_point_feasible | 是 |

`rejected_unstable`：

| t_anom | objective | subset_p10 |
|---|---|---|
| 0.2200 | 0.9498 | 0.9365 |
| 0.2400 | 0.9526 | 0.9396 |

`table`：

| t_anom | objective | guard_ok | precision | recall | matched | n_pred | min_cause_recall | subset_p10 |
|---|---|---|---|---|---|---|---|---|
| 0.0500 | 0.7227 | 是 | 0.0136 | 0.9398 | 442 | 18405 | 0.9899 | - |
| 0.0600 | 0.7275 | 是 | 0.0152 | 0.9398 | 442 | 16715 | 0.9899 | - |
| 0.0800 | 0.7373 | 是 | 0.0197 | 0.9398 | 442 | 13272 | 0.9899 | - |
| 0.1000 | 0.7474 | 是 | 0.0272 | 0.9398 | 442 | 9927 | 0.9899 | - |
| 0.1200 | 0.7622 | 是 | 0.0456 | 0.9398 | 442 | 6516 | 0.9899 | - |
| 0.1400 | 0.8019 | 是 | 0.1313 | 0.9372 | 441 | 2913 | 0.9848 | - |
| 0.1600 | 0.9254 | 是 | 0.6241 | 0.9372 | 441 | 673 | 0.9848 | - |
| 0.1800 | 0.9392 | 是 | 0.7118 | 0.9343 | 440 | 596 | 0.9797 | - |
| 0.2000 | 0.9435 | 是 | 0.7406 | 0.9343 | 440 | 574 | 0.9797 | - |
| 0.2200 | 0.9498 | 是 | 0.7864 | 0.9318 | 440 | 556 | 0.9797 | 0.9365 |
| 0.2400 | 0.9526 | 是 | 0.8104 | 0.9271 | 439 | 545 | 0.9677 | 0.9396 |
| 0.2600 | 0.9565 | 是 | 0.8404 | 0.9271 | 439 | 535 | 0.9677 | 0.9456 |
| 0.2800 | 0.9590 | 是 | 0.8604 | 0.9271 | 439 | 527 | 0.9677 | - |
| 0.3000 | 0.9601 | 是 | 0.8686 | 0.9271 | 439 | 525 | 0.9677 | - |
| 0.3200 | 0.9616 | 是 | 0.8812 | 0.9271 | 439 | 521 | 0.9677 | - |

### search.select

| 欄位 | 值 |
|---|---|
| tol | 0.0030 |

#### select.domains / EO

| 欄位 | 值 |
|---|---|
| objective | A |
| chosen_rank | 0 |

`table`：

| rank | objective | guard_ok | subset_mean | subset_p10 | subset_min | subset_std |
|---|---|---|---|---|---|---|
| 0 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 1 | 0.9754 | 是 | 0.9752 | 0.9695 | 0.9665 | 0.0047 |
| 2 | 0.9754 | 是 | 0.9752 | 0.9695 | 0.9665 | 0.0047 |
| 3 | 0.9753 | 是 | 0.9751 | 0.9694 | 0.9664 | 0.0047 |
| 4 | 0.9753 | 是 | 0.9751 | 0.9694 | 0.9664 | 0.0047 |
| 5 | 0.9753 | 是 | 0.9751 | 0.9694 | 0.9664 | 0.0047 |
| 6 | 0.9752 | 是 | 0.9751 | 0.9694 | 0.9663 | 0.0047 |
| 7 | 0.9752 | 是 | 0.9751 | 0.9694 | 0.9663 | 0.0047 |
| 8 | 0.9752 | 是 | 0.9751 | 0.9694 | 0.9663 | 0.0047 |
| 9 | 0.9752 | 是 | 0.9751 | 0.9694 | 0.9663 | 0.0047 |
| 10 | 0.9752 | 是 | 0.9751 | 0.9694 | 0.9663 | 0.0047 |
| 11 | 0.9752 | 是 | 0.9751 | 0.9694 | 0.9663 | 0.0047 |

#### select.domains / IR_gray

| 欄位 | 值 |
|---|---|
| objective | A |
| chosen_rank | 0 |

`table`：

| rank | objective | guard_ok | subset_mean | subset_p10 | subset_min | subset_std |
|---|---|---|---|---|---|---|
| 0 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 1 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 2 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 3 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 4 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 5 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 6 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 7 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 8 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 9 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 10 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |
| 11 | 0.9754 | 是 | 0.9752 | 0.9696 | 0.9665 | 0.0047 |

#### select.domains / IR_pseudo

| 欄位 | 值 |
|---|---|
| objective | B |
| chosen_rank | 0 |

`table`：

| rank | objective | guard_ok | subset_mean | subset_p10 | subset_min | subset_std |
|---|---|---|---|---|---|---|
| 0 | 0.9669 | 是 | 0.9680 | 0.9591 | 0.9575 | 0.0071 |
| 1 | 0.9669 | 是 | 0.9680 | 0.9591 | 0.9575 | 0.0071 |
| 2 | 0.9669 | 是 | 0.9680 | 0.9591 | 0.9575 | 0.0071 |
| 3 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 4 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 5 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 6 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 7 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 8 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 9 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 10 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |
| 11 | 0.9669 | 是 | 0.9679 | 0.9590 | 0.9574 | 0.0070 |

#### select.snap_fallback / IR_gray

| 欄位 | 值 |
|---|---|
| objective_snap_on | 0.9754 |
| objective_snap_off | 0.9684 |
| loss_of_snap | -0.0070 |
| max_loss | 0.0010 |
| snap | 是 |

#### select.snap_fallback / IR_pseudo

| 欄位 | 值 |
|---|---|
| objective_snap_on | 0.9669 |
| objective_snap_off | 0.9620 |
| loss_of_snap | -0.0049 |
| max_loss | 0.0010 |
| snap | 是 |

## 7. Stage 1–4 摘要

### Stage 1：IR 前處理與 thermal_v3 gates

verdict **WARN**；HARD 失敗 []；WARN 失敗 ["ch2 content"]；`fallback` {"IR_gray": false, "IR_pseudo": false, "IR_pseudo_test": false}；`detrend_effective` 是。

| gate | level | 結果 | value | rule |
|---|---|---|---|---|
| thermal_v3 vs v2 (IR_gray) | AUTO | PASS | {"fallback": false, "worse_on": [], "ALL": {"u3_raw": 1.0, "u_v2": 0.9977}, "G02": {"u3_raw": 1.0, "u_v2": 0.9947}} | top-k recall of u3_raw >= top-k recall of u_v2 - 0.01 overall and on G02 |
| thermal_v3 vs v2 (IR_pseudo) | AUTO | PASS | {"fallback": false, "worse_on": [], "ALL": {"u3_raw": 0.9595, "u_v2": 0.8941}, "G02": {"u3_raw": 0.9632, "u_v2": 0.9684}} | top-k recall of u3_raw >= top-k recall of u_v2 - 0.01 overall and on G02 |
| thermal_v3 targets | WARN | PASS | {"auc": 0.988, "topk_recall": 0.9595, "exact": 0.9206} | AGC copy: AUROC >= 0.985 and top-k recall >= 0.9 |
| AGC contrast | HARD | PASS | 56.0000 | median iqr_post of eval copies with n_modules >= 28 in [50.0, 65.0] |
| AGC saturation | HARD | PASS | {"frac240": 0.0601, "frac250": 0.0253} | all eval copies: mean frac240 in [0.045, 0.075], mean frac250 in [0.012, 0.032] |
| sigma (train_orig) | WARN | PASS | 1.0000 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| sigma (train_agc) | WARN | PASS | 1.0000 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| sigma (test_gray) | WARN | PASS | 1.0000 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| sigma (test_pseudo) | WARN | PASS | 1.0000 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| channel amplitude match | HARD | PASS | {"ch1_p999": {"train_agc_array_p50": 190.2814, "test_pseudo_p50": 203.6222, "rel_diff": 0.0655}, "ch2_p99_gain_invariance": {"train_agc_array_p50": 30.3525, "t… | train agc copies with n_modules >= 28: median ch1_p999 within 15% of the test-pseudo median AND median ch2_p99 within 15% of the median of their gray originals |
| ch2 content | WARN | FAIL | {"train_agc_array_p50": 30.3525, "test_pseudo_p50": 58.9039, "rel_diff": 0.4847} | median ch2_p99 of those copies within 15% of the test-pseudo median (scene texture, not gain) |
| ch1 head-room | WARN | PASS | 203.6222 | test pseudo median ch1_p999 >= 200 |
| warm zone | WARN | PASS | 0.5473 | test pseudo median mm_std_post / mm_std_pre <= 0.6 |

### Stage 2：偵測器、候選框、pseudo-labels

`r2_skip` = 否。

| pseudo-label summary | 值 |
|---|---|
| signature | 739287fd6916510ac7d4c826b76d336707e8ea31 |
| time | 2026-11-23 03:02:09 |
| smoke | 否 |
| n_images | 696 |
| n_rows | 13506 |
| per_domain | {"IR_gray": {"n_images": 496, "ready": 281, "ready_rate": 0.5665, "eligible": 261, "used_det": 160, "n_modules": 11455, "n_pos": 8, "n_pos_v0": 0, "n_pos_v0_required": 0, "n_pos_v0_ignored": 8, "n_hardneg": 0, "n_amb": 1251, "images_with_pos": 7, "images_with… |
| used_det_images | {"IR_gray": 160, "IR_pseudo": 60} |
| n_pos | 9 |
| n_pos_by_domain | {"IR_gray": {"with_v0_required": 0, "without_v0_required": 8, "as_configured": 8}, "IR_pseudo": {"with_v0_required": 1, "without_v0_required": 2, "as_configured": 1}} |
| clf_pseudo_label_rows | {"pos": 9, "hardneg": 0} |
| thresholds | {"ready": {"mask_iou": 0.97, "mean_vote": 0.85, "min_vote": 0.6, "min_mask_frac": 0.5, "amb_vote": [0.25, 0.6]}, "pos": {"t_obb": 0.5, "t_seg": 0.25, "t_gray": 0.35, "require_v0": {"IR_pseudo": true, "IR_gray": false}, "rank_max": 3, "rank_rel": 0.05, "z_min"… |
| r2_skip | 否 |
| min_images_pseudo | 40 |
| warnings | ["n_pos 9 < min_pos_warn 10: the round-2 detectors and the v3 classifier get (almost) no pseudo-positive"] |
| n_vis | 40 |

| stage2_v2_report | 值 |
|---|---|
| meta | {"time": "2026-11-23 05:51:38", "smoke": false, "plan": "/home/joe/aicup/plan_v2", "schedule": "reduced", "folds": [0, 1, 2, 3, 4], "fuse_iou": 0.5, "min_score": 0.02, "min_member_area": 1.0, "note": "IR: strict folds (honest). EO: inherited v1 folds (optimis… |
| models | {"r1_seg_f0": {"results": {"n_rows": 20, "select_metric": "metrics/mAP50-95(M)", "best": {"epoch": 19, "metrics/precision(B)": 0.998, "metrics/recall(B)": 0.9828, "metrics/mAP50(B)": 0.9927, "metrics/mAP50-95(B)": 0.9833, "metrics/precision(M)": 0.998, "metri… |
| IR_r1 | {"oof": {"orig": {"domain": "IR_gray", "n_images": 1046, "n_candidates": 28309, "gt_recall": {"solar_panel": {"n_gt": 26257, "recall_iou50": 0.9936, "recall_iou75": 0.9833, "mean_best_iou": 0.9365}, "hotspot": {"n_gt": 444, "recall_iou50": 0.991, "recall_iou7… |
| IR_final | {"oof": {"orig": {"domain": "IR_gray", "n_images": 1046, "n_candidates": 28406, "gt_recall": {"solar_panel": {"n_gt": 26257, "recall_iou50": 0.9951, "recall_iou75": 0.9875, "mean_best_iou": 0.939}, "hotspot": {"n_gt": 444, "recall_iou50": 0.9932, "recall_iou7… |
| pseudo_labels | {"signature": "739287fd6916510ac7d4c826b76d336707e8ea31", "time": "2026-11-23 03:02:09", "smoke": false, "n_images": 696, "n_rows": 13506, "per_domain": {"IR_gray": {"n_images": 496, "ready": 281, "ready_rate": 0.5665, "eligible": 261, "used_det": 160, "n_mod… |
| r1_vs_r2 | {"r2_skipped": false, "oof_orig_gt_recall": {"r1": {"solar_panel": {"n_gt": 26257, "recall_iou50": 0.9936, "recall_iou75": 0.9833, "mean_best_iou": 0.9365}, "hotspot": {"n_gt": 444, "recall_iou50": 0.991, "recall_iou75": 0.9842, "mean_best_iou": 0.9457, "reca… |
| corner | {"EO": {"study": {"params": {"rep_per_source": true, "weight_pow": 1.0, "arch_w": {"seg": 1.0, "obb": 1.0, "obbg": 1.0}, "trim_k": 2.5, "trim_max_frac": 0.4, "min_n_trim": 3, "tau_floor_px": 0.35, "tau_floor_rel": 0.004, "min_iou_ref": 0.9, "min_member_area":… |

### Stage 3：IR 分類器 v3

| stage3_v2_ablation | 值 |
|---|---|
| score_cols | ["p_anom", "p_vis", "p_tab", "p_anom_cal", "p_tab_v3", "p_tab_ctx", "p_anom_convnext", "p_anom_swin", "v3_score", "v2_zknn"] |
| array_min_modules | 28 |
| views | {"orig": {"domain": "IR_gray", "gt": {"all": {"p_anom": {"auprc": 0.9964912820572016, "auroc": 0.9999535945283746, "n": 26701, "n_pos": 444}, "p_vis": {"auprc": 0.9959198140323515, "auroc": 0.9999451883616106, "n": 26701, "n_pos": 444}, "p_tab": {"auprc": 0.9… |
| test | {"IR_gray": {"n_rows": 13931, "n_images": 496, "n_pl_heldout": 3627, "n_f_anom_obb_ge_0.5": 56, "median_p_anom_f_anom_obb_ge_0.5": 0.9673111498355865, "median_p_anom_cal_f_anom_obb_ge_0.5": 0.9812029074118378, "median_p_vis_f_anom_obb_ge_0.5": 0.9600446462631… |
| note | orig view = IR_gray, agc view = IR_pseudo (AGC copy of the train image); v1 reference: median p_anom 0.02 on pseudo-colour test candidates with f_anom_obb >= 0.5 |
| time | 2026-11-23 09:37:23 |
| smoke | 否 |
| archs | ["convnext", "swin"] |
| folds | [0, 1, 2, 3, 4] |
| complete | 是 |
| tab_hgb | {"params": {"threads": 8, "max_iter": 250, "learning_rate": 0.06, "max_leaf_nodes": 31, "min_samples_leaf": 40, "l2": 1.0, "max_normals": 60000}, "folds": {"0": {"train_pos": 1530, "train_neg": 94871, "neg_used": 60000, "pl_rows": 9, "oof_rows": 14038, "test_… |
| calibration | {"method": "platt", "folds": [0, 1, 2, 3, 4], "pseudo_min_modules": 28, "calib_min_pos": 30, "time": "2026-11-23 09:37:19", "IR_gray": {"fit_set": "all", "n_fit": 28387, "n_fit_pos": 441, "n_cand_rows": 28387, "n_cand_pos": 441, "n_array_rows": 21692, "n_arra… |

### Stage 4：成因句

| vlm_plan | 值 |
|---|---|
| mode | reuse_v1 |
| test_adapters | [0, 1] |
| reuse_iou | 0.9000 |
| infer_budget_h | 1.0000 |
| s_per_row | 0.4900 |
| n_budget | 3673 |
| n_pool | 3611 |
| n_cache | 836 |
| n_infer | 2775 |
| n_none | 0 |
| by_domain | {"IR_gray": {"n_pool": 1753, "n_cache": 130, "n_infer": 1623, "n_none": 0, "n_budget": 3673}, "IR_pseudo": {"n_pool": 1858, "n_cache": 706, "n_infer": 1152, "n_none": 0, "n_budget": 3673}} |
| n_v1_cache_rows | 1102 |
| est_infer_h | 0.7550 |
| min_priority_inferred | 0.0000 |
| max_priority_dropped | - |
| sig | {"feat": "4e952336961652155f4a806629908fdb", "cfg": "5096023e4a3deec9651ac8775930e5d1"} |

| mbr_params | 值 |
|---|---|
| fusion | {"hotspot": {"a": 0.733883827024076, "b": 0.18519143476174452, "g": 0.6909470910090837, "nll": 0.08536502532865227, "b_unbounded": 0.1851793284936387, "a_clf": 0.9204184139549489, "g_clf": 0.6068902956226203, "nll_clf": 0.09145227226406519, "n": 444, "n_with_… |
| fusion_cross_fit_by_fold | {"0": {"a": 1.6566817771412528, "b": 0.255560513075593, "g": -0.9955162236885856, "nll": 0.016532073308785752, "b_unbounded": 0.2555713895074196, "a_clf": 1.9372750301495305, "g_clf": -1.2486140399599894, "nll_clf": 0.019671296612307387, "n": 381, "n_with_vlm… |
| lam | 0.2500 |
| beta | 0.0000 |
| cause_weights | - |
| pool | all |
| criterion | mean_f1 |
| xmodal | {"level": "image", "match_tol": 0.08, "t_e": 0.5, "alpha": 1.0, "w_e1": 0.5, "w_e0": 0.0, "max_abs_log": 4.0} |
| vlm_mode | reuse_v1 |
| vlm_oof_leaky | 是 |
| b_max_leaky | 0.5000 |

| stage4_v2_report | 值 |
|---|---|
| features | {"oof": {"n_rows": 7335, "n_features": 101, "by": {"agc/cand": {"n": 3255, "n_images": 1046, "by_domain": {"IR_pseudo": 3255}, "pool_reason": {"rank": 2559, "det+cls+rank": 419, "cls+rank": 97, "det": 74, "det+rank": 50, "cls": 41, "det+cls": 15}, "n_with_cau… |
| clf | {"model": "hgb", "chosen_kind": null, "temperature": 1.2627285218555022, "temperature_oof_by_fold": {"0": 0.9872320123808832, "1": 1.2918325364734993, "2": 1.3877786148020856, "3": 1.270508503518645, "4": 1.2860516304733434}, "folds": [0, 1, 2, 3, 4], "fold_k… |
| vlm_plan | {"mode": "reuse_v1", "test_adapters": [0, 1], "reuse_iou": 0.9, "infer_budget_h": 1.0, "s_per_row": 0.49, "n_budget": 3673, "n_pool": 3611, "n_cache": 836, "n_infer": 2775, "n_none": 0, "by_domain": {"IR_gray": {"n_pool": 1753, "n_cache": 130, "n_infer": 1623… |
| vlm | {"mode": "reuse_v1", "test_adapters": [0, 1], "n_test_rows": 3611, "test_vlm_src": {"v2_infer": 2775, "v1_cache": 836}, "test_by_domain": {"IR_pseudo": 1858, "IR_gray": 1753}, "n_oof_rows": 444, "oof_vlm_src": {"v1_oof_leaky": 444}, "vlm_oof_leaky": true, "in… |
| mbr | {"choice": {"fusion": {"hotspot": {"a": 0.733883827024076, "b": 0.18519143476174452, "g": 0.6909470910090837, "nll": 0.08536502532865227, "b_unbounded": 0.1851793284936387, "a_clf": 0.9204184139549489, "g_clf": 0.6068902956226203, "nll_clf": 0.091452272264065… |
| fill | {"n_request": 285, "n_rows": 285, "n_polygons": 9, "vlm_src": {"v1_cache": 217, "v2_infer": 68}, "reason_src": {"vlm+clf+xm": 285}, "fill_max_rows": 1000, "dry": false} |

## 8. 提交檔、cliff guard、count guard

| 檔案 | 種類 | crack | gray hotspot | 其中逐字保留 | pseudo hotspot | pseudo 有 hotspot 影像 | gate | rescue | hedge 數 | hedge 率 | vlm_cover | xmc 改寫 | coverage 改寫 | 矛盾 | 官方 --check |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sub_v2_primary | variant | 41 | 194 | 179 | 150 | 86 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0 | 0 | 0 | PASS |
| sub_v2_high_prec | variant | 41 | 188 | 179 | 105 | 64 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0 | 0 | 0 | PASS |
| sub_v2_cliff_safe | variant | 41 | 246 | 179 | 337 | 143 | 0 | 31 | 0 | 0.0000 | 1.0000 | 0 | 1 | 0 | PASS |
| sub_v2_L1_pseudo_only | ladder | 41 | 179 | 179 | 150 | 86 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0 | 0 | 0 | PASS |
| sub_v2_L2 | ladder | 41 | 194 | 179 | 150 | 86 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0 | 0 | 0 | PASS |
| sub_v2_L3 | ladder | 41 | 194 | 179 | 150 | 86 | 0 | 0 | 0 | 0.0000 | 1.0000 | 0 | 0 | 0 | PASS |

### 保護集合覆蓋率（`probeC_gray` 必須 100 % 逐字；其餘集合只在該 variant 啟用時才會被補上）

| 檔案 | 集合 | 物件數 | 逐字相同 | 被 hotspot 覆蓋 | 覆蓋率 |
|---|---|---|---|---|---|
| sub_v2_primary | probeC_gray | 179 | 179 | 179 | 1.0000 |
| sub_v2_primary | v1_primary_pseudo | 87 | 0 | 87 | 1.0000 |
| sub_v2_primary | v2_probeC_rule | 182 | 0 | 164 | 0.9011 |
| sub_v2_primary | probeC_pseudo_supported | 219 | 0 | 94 | 0.4292 |
| sub_v2_high_prec | probeC_gray | 179 | 179 | 179 | 1.0000 |
| sub_v2_high_prec | v1_primary_pseudo | 87 | 0 | 49 | 0.5632 |
| sub_v2_high_prec | v2_probeC_rule | 182 | 0 | 163 | 0.8956 |
| sub_v2_high_prec | probeC_pseudo_supported | 219 | 0 | 77 | 0.3516 |
| sub_v2_cliff_safe | probeC_gray | 179 | 179 | 179 | 1.0000 |
| sub_v2_cliff_safe | v1_primary_pseudo | 87 | 0 | 87 | 1.0000 |
| sub_v2_cliff_safe | v2_probeC_rule | 182 | 0 | 182 | 1.0000 |
| sub_v2_cliff_safe | probeC_pseudo_supported | 219 | 0 | 219 | 1.0000 |
| sub_v2_L1_pseudo_only | probeC_gray | 179 | 179 | 179 | 1.0000 |
| sub_v2_L1_pseudo_only | v1_primary_pseudo | 87 | 0 | 87 | 1.0000 |
| sub_v2_L1_pseudo_only | v2_probeC_rule | 182 | 0 | 160 | 0.8791 |
| sub_v2_L1_pseudo_only | probeC_pseudo_supported | 219 | 1 | 94 | 0.4292 |
| sub_v2_L2 | probeC_gray | 179 | 179 | 179 | 1.0000 |
| sub_v2_L2 | v1_primary_pseudo | 87 | 0 | 87 | 1.0000 |
| sub_v2_L2 | v2_probeC_rule | 182 | 0 | 164 | 0.9011 |
| sub_v2_L2 | probeC_pseudo_supported | 219 | 1 | 94 | 0.4292 |
| sub_v2_L3 | probeC_gray | 179 | 179 | 179 | 1.0000 |
| sub_v2_L3 | v1_primary_pseudo | 87 | 0 | 87 | 1.0000 |
| sub_v2_L3 | v2_probeC_rule | 182 | 0 | 164 | 0.9011 |
| sub_v2_L3 | probeC_pseudo_supported | 219 | 0 | 94 | 0.4292 |

### count guard（IR_pseudo hotspot 數量先驗；先收緊 gate 再動 `t_anom`）

| variant | 啟用 | 範圍 | 之前 | 之後 | 調整步數 | 調整後參數 | 無法達成 |
|---|---|---|---|---|---|---|---|
| primary | 是 | [150, 700] | 143 | 150 | 1 | {"g_u": 0.995, "g_t_det": 0.5, "g_k": 3, "gate": true, "rescue": false, "t_anom": 0.31} | 否 |
| high_prec | 是 | [100, 700] | 33 | 105 | 10 | {"g_u": 0.995, "g_t_det": 0.5, "g_k": 3, "gate": false, "rescue": false, "t_anom": 0.32} | 否 |
| cliff_safe | 是 | [150, 900] | 337 | 337 | 0 | {"g_u": 0.995, "g_t_det": 0.5, "g_k": 3, "gate": true, "rescue": true, "t_anom": 0.26} | 否 |

### 成因句分布（每個 hotspot cluster 的輸出句數；`verbatim_h0_n` = 逐字保留物件中使用 H0 的數量）

| 檔案 | 每 cluster 句數 | reason_src | verbatim_h0_n | eo_hedge_n | warnings |
|---|---|---|---|---|---|
| sub_v2_primary | {"hotspot_0": 94, "hotspot_1": 235, "hotspot_2": 5, "hotspot_3": 10} | {"vlm+clf+xm": 165} | 88 | 2 | [] |
| sub_v2_high_prec | {"hotspot_0": 94, "hotspot_1": 187, "hotspot_2": 2, "hotspot_3": 10} | {"vlm+clf+xm": 114} | 88 | 2 | [] |
| sub_v2_cliff_safe | {"hotspot_0": 105, "hotspot_1": 462, "hotspot_2": 5, "hotspot_3": 11} | {"coverage": 1, "vlm+clf+xm": 403} | 88 | 2 | [] |
| sub_v2_L1_pseudo_only | {"hotspot_0": 94, "hotspot_1": 224, "hotspot_2": 1, "hotspot_3": 10} | {"vlm+clf+xm": 150} | 88 | 0 | [] |
| sub_v2_L2 | {"hotspot_0": 94, "hotspot_1": 235, "hotspot_2": 5, "hotspot_3": 10} | {"vlm+clf+xm": 165} | 88 | 0 | [] |
| sub_v2_L3 | {"hotspot_0": 94, "hotspot_1": 235, "hotspot_2": 5, "hotspot_3": 10} | {"vlm+clf+xm": 165} | 88 | 0 | [] |

建議上傳順序：L1_pseudo_only -> L2 -> L3 -> primary。upload L1 -> L2 -> L3 -> primary, one at a time; stop at the last rung that did not drop on the leaderboard (each rung changes one thing). Nothing is uploaded by the pipeline.

v1 參考（同一批測試影像）：{"primary": {"IR_gray_hotspots": 40, "IR_pseudo_hotspots": 87, "cracks": 41}, "probeB": {"IR_gray_hotspots": 40, "IR_pseudo_hotspots": 1091, "cracks": 41}, "probeC": {"IR_gray_hotspots": 179, "IR_pseudo_hotspots": 1091, "cracks": 41}}

### 指名影像（`v1_vs_v2_test_audit/named.json`）

| 影像 | 規則 | domain | 各檔 hotspot 數 | v2 檔未通過者 |
|---|---|---|---|---|
| test_612 | must_hit | IR_gray | {"v0": 2, "v1_primary": 1, "v1_probeB": 1, "v1_probeC": 2, "v2_L1_pseudo_only": 2, "v2_L2": 2, "v2_L3": 2, "v2_primary": 2, "v2_high_prec": 2, "v2_cliff_safe": 2} | PASS |
| test_147 | must_hit | IR_gray | {"v0": 2, "v1_primary": 0, "v1_probeB": 0, "v1_probeC": 1, "v2_L1_pseudo_only": 1, "v2_L2": 1, "v2_L3": 1, "v2_primary": 1, "v2_high_prec": 1, "v2_cliff_safe": 2} | PASS |
| test_413 | must_be_empty | IR_gray | {"v0": 1, "v1_primary": 0, "v1_probeB": 0, "v1_probeC": 0, "v2_L1_pseudo_only": 0, "v2_L2": 0, "v2_L3": 0, "v2_primary": 0, "v2_high_prec": 0, "v2_cliff_safe": 0} | PASS |
| test_017 | warn_only | IR_gray | {"v0": 1, "v1_primary": 0, "v1_probeB": 0, "v1_probeC": 0, "v2_L1_pseudo_only": 0, "v2_L2": 0, "v2_L3": 0, "v2_primary": 0, "v2_high_prec": 0, "v2_cliff_safe": 0} | {"v2_L1_pseudo_only": "WARN", "v2_L2": "WARN", "v2_L3": "WARN", "v2_primary": "WARN", "v2_high_prec": "WARN",… |
| test_330 | vis | IR_pseudo | {"v0": 3, "v1_primary": 0, "v1_probeB": 22, "v1_probeC": 22, "v2_L1_pseudo_only": 0, "v2_L2": 0, "v2_L3": 0, "v2_primary": 0, "v2_high_prec": 0, "v2_cliff_safe": 3} | - |
| test_543 | vis | IR_pseudo | {"v0": 3, "v1_primary": 1, "v1_probeB": 5, "v1_probeC": 5, "v2_L1_pseudo_only": 4, "v2_L2": 4, "v2_L3": 4, "v2_primary": 4, "v2_high_prec": 4, "v2_cliff_safe": 6} | - |
| test_586 | vis | IR_pseudo | {"v0": 15, "v1_primary": 0, "v1_probeB": 3, "v1_probeC": 3, "v2_L1_pseudo_only": 1, "v2_L2": 1, "v2_L3": 1, "v2_primary": 1, "v2_high_prec": 1, "v2_cliff_safe": 2} | - |

## 9. 誠實評估聲明（合約第 12 節）

| 元件 | 其 OOF 背後模型所用的 folds | 狀態 |
|---|---|---|
| IR 偵測器 r1 / r2、IR 候選框（兩個視角） | strict | 對 GT 誠實（r2 由同一 fold 的 r1 權重微調；pseudo-label 只來自測試影像） |
| pseudo-label 蒸餾 | — | **間接洩漏，未消除**：round-1 測試候選框融合了全部 5 個 fold 模型，fold k 的 round-2 偵測器 / v3 分類器所用的 pseudo-label 因此帶有看過 fold k 驗證 GT 的其他模型的資訊；`crossfit` 只避免測試影像的自我預測。預期影響小，故 `stage2_v2_report.json` 的 R1 對 R2 OOF 差值是真實增益的上界 |
| IR 分類器 v3、`p_tab`、Platt 校準 | strict，cross-fit | 誠實（pseudo-label 列有同上的但書） |
| IR 成因分類器、融合 `(a, g)`、跨模態表 | strict，cross-fit | 誠實，但 `xm_e` 使用 EO v1 OOF `p_anom`（洩漏、有標註） |
| VLM（`reuse_v1`） | v1 folds | OOF 機率洩漏，只有 `b` 使用且上限 `b_max_leaky`；測試推論無洩漏 |
| EO 偵測器、EO 候選框、EO 分類器、EO 成因句 | v1 folds（166 個 segment 中 38 個被切開） | **樂觀**；EO 決策門檻凍結為 v1 值，只搜尋 snap / offset 幾何；EO 列標記 `oof_leaky_v1` / `fold_src = v1` |
| 角點 consensus 參數、`geom_src` | OOF cluster 有 4（EO）/ 6（IR）個來源，測試 cluster 為 20 / 30 | 調參時的修剪情境與實際提交不同；以 label-free 的 OOF 對測試 proxy 與 `geom_allowed` 緩解，未消除 |
| Stage-5 IR_pseudo domain | strict，在 AGC 複本上，TIoU 只計陣列影像（>= 28 片） | 對 fold 誠實，但這是偽彩色相機的**模擬**（ironbow + AGC + JPEG），不是真實偽彩色資料；測試的 `u3` 用測試自參考，OOF 用模擬參考 |
| pseudo-label 影像的測試列 | 只用 held-out fold 模型（`pl_heldout`） | 異常證據沒有自我預測造成的膨脹 |

strict folds 之下仍然存在的樂觀來源：hotspot 成因與 4 個 group（G01–G04）混淆；`hotspot_2`（G03）與 `crack_2`（G07）是同一片實體模組在多個 segment 中出現；不同 segment 之間仍有 D < 0.12 的跨 fold 影像對（segment 是 complete-linkage 聚類）。

本次執行：`stage4.vlm.mode` = reuse_v1；`r2_skip` = 否；schedule = reduced；smoke = 否。

## 10. 本報告的 warnings

（無）

