# plan_v1 inter-stage data contract (Stages 2–5)

All tables are parquet (pyarrow), written with `common.save_df`. Polygons are JSON strings
(`common.poly_to_json` / `common.poly_from_json`), **original image pixel coordinates**, quads ordered with
`common.order_quad`. `key` = `common.key_of(split, mod, stem)`. Train rows are **OOF** (produced by the fold
model for which that image is in the validation fold); test rows are averaged/pooled over the 5 fold models.
Paths below are relative to `common.PLAN` (so smoke runs write to their own tree).

## Stage 2 — detectors
### `oof/det_raw_polys.parquet`, `test_preds/det_raw_polys.parquet`
| col | type | note |
|---|---|---|
| key, split, mod, stem | str | |
| fold | int | model fold (OOF: = image fold; test: 0..4) |
| arch | str | `seg` \| `obb` |
| tta | str | `none` \| `hflip` (predictions mapped back to the original frame) |
| label | str | `solar_panel` \| `crack` (EO) \| `hotspot` (IR) |
| conf | float | |
| poly | str | 4-pt quad JSON (seg: `quad_from_mask`/contour → quad; obb: corners) |
| raw_poly | str \| null | seg: simplified contour JSON (≤ 32 pts); obb: null |

Checkpoints: `checkpoints/det_{eo,ir}_{seg,obb}/fold{k}/best.pt` = the selected weights (default
`stage2.ckpt_select: last` = Ultralytics last.pt of the fixed schedule, so fold-val images never take part in model
selection; `best` = Ultralytics best-fitness) (+ `results.csv`, `args.yaml`, `train_info.json`).

### `oof/candidates.parquet`, `test_preds/candidates.parquet` (fused module candidates, fixed geometry)
| col | type | note |
|---|---|---|
| key, split, mod, stem | str | |
| cand_id | int | unique within key |
| poly | str | fused quad JSON |
| n_src, n_src_total | int | #(model,tta) sources in the cluster / available for this image (OOF 4, test 20) |
| f_vote | float | n_src / n_src_total |
| f_panel_seg, f_panel_obb, f_anom_seg, f_anom_obb | float | Σ conf over sources of that arch&class ÷ #sources of that arch available (missing = 0) |
| f_max_panel, f_max_anom | float | max conf over sources of ONE fold model (test: mean over the fold models, absent = 0) |
| area, aspect | float | quad area (px²), long/short side |
| rel_area | float | area ÷ median candidate area in the image |
| mask_frac | float | fraction of quad area that is non-black (stage-1 mask) |
| corner_std | float | corner disagreement across sources ÷ sqrt(area) |
| f_fold_frac, f_vote_fold | float | fraction of the image's fold models with a source in the cluster (OOF 1.0) / mean vote n_src_g ÷ 4 of those models (OOF = f_vote) |
| *(more `f_*` allowed — document them in the stage-2 docstring)* | | |

**Fold comparability (test vs OOF):** geometry is fused over all sources, but every source-dependent feature
(f_max_*, f_panel_*/f_anom_*, corner_std, f_mean_iou, f_arch_iou, f_anom_ratio, f_conf_max, f_conf_rank,
f_cover_hi, f_overlap_max, rel_area, f_n_cand_img) is computed per fold model over its own 4 sources and averaged
over the fold models (intensities over all models, absent = 0; ratios / shapes over the models that see the module),
so a test candidate's features have the OOF scale (stage2_candidates docstring).
| **OOF only:** gt_idx | int | index into `common.load_gt()[key]` of best-IoU GT (-1 if IoU < 0.1) |
| gt_iou | float | |
| gt_label | str \| null | label of that GT |
| gt_cause | str \| null | `reasonbank.cause_of_reason` cluster id if anomaly |

## Stage 3 — crop classifiers
### `oof/crop_cls_probs.parquet`, `test_preds/crop_cls_probs.parquet`
One row per candidate (`source='cand'`, `cand_id`≥0, `gt_idx`=-1) **and**, for train only, one row per GT
object (`source='gt'`, `cand_id`=-1, `gt_idx`≥0; OOF w.r.t. the image's fold).
| col | type | note |
|---|---|---|
| key, split, mod, stem, source | str | |
| cand_id, gt_idx | int | |
| p_anom_convnext, p_anom_swin, p_anom | float | per-arch (TTA-averaged) and mean anomaly probability |
| cause_probs | str | JSON `{cluster_id: p}` over `reasonbank.clusters_for(ANOM[mod])` (arch mean) |
| emb_0 … emb_31 | float | PCA-32 of the penultimate (fused visual + tabular) features (PCA fit per modality on train GT rows) |
| p_vis | float | visual-only ablation: same networks, tabular embedding replaced by the learned null embedding (arch mean) |
| p_tab | float | tabular-only HistGradientBoosting on `ctx_*` + thermal_v2 columns, same folds (test: mean of the 5 fold models) |
| tv_mode | str | how the thermal_v2 module set of the row was formed: `base` \| `replace` \| `add` \| `gt_fallback` (below) |
| tv_n_set | int | size of that module set |
| ctx_* | float | context features used (relative brightness/temperature etc.; NaN for the other modality) |
| *thermal_v2.FEATURE_COLS_IR* | float | `v2_dself, v2_dself_n, v2_zknn, v2_zknn_dself, v2_zglob, v2_zglob_dself, v2_sat_frac, geo_hot_area_frac, geo_axis_ratio, geo_through_long, geo_through_short, geo_n_blobs_norm, low_res_flag` (IR rows; **0.0 on EO rows**) |
| *thermal_v2.FEATURE_COLS_EO* | float | `eo_rel_L, eo_rel_L_z, eo_rel_contrast, eo_highlight_frac` (EO rows; **0.0 on IR rows**) |
| v2_score | float | `thermal_v2.v2_score` (label-free ECDF of v2_dself / v2_zknn + 0.5·v2_sat_frac; IR rows, 0.0 on EO rows). A ranking signal: compare within an image / domain, never transfer absolute gray thresholds to the pseudo-colour test IR |

**thermal_v2 columns: pixels and module set (identical for GT, OOF-candidate and test rows).**
Measured with `src/thermal_v2.py` (inset polygon, exact pixel set) on the row's own pixels: IR = `cache/ir_gray`
(test pseudo-colour IR = the inverted gray); EO = RAW rgb. The k-NN / global robust z's, the median-of-P99 hot
threshold and the EO medians are relative to a module set V built from the image's **Stage-2 candidates**
(OOF candidates for train images, test candidates for test images):
B = candidates with `f_vote_fold >= 0.25`, `f_fold_frac >= 0.5` (fold-comparable vote: OOF = every candidate of the
image's model, test = modules the majority of the fold models see) and `mask_frac >= 0.5` (none → all), greedy NMS at
IoU > 0.3 in the order
(f_vote, max(f_max_panel, f_max_anom)) desc. V(row) = B with the row's quad t swapped in: `base` (t ∈ B → V = B),
`replace` (t overlaps a member with IoU > 0.3 → the max-IoU member is replaced by t; GT rows, suppressed duplicates),
`add` (no such member → V = B + t), `gt_fallback` (train image without candidates → V = its GT quads).
So GT rows see the neighbours a perfectly localised candidate of the same module would see. Config:
`stage3.v2.{min_vote,min_fold_frac,min_mask_frac,nms_iou,replace_iou}`. Training-only crop sets carry the same columns computed on
their own re-rendered image (IR colormap round-trip twins: on the SAME round-tripped gray; EO glare twins: on the
glare-painted RAW). Per-set tables: `cache/scratch/crops/{set}_{MOD}.v2.parquet` (key `row`, + `v2_peak`, `v2_p50`,
`tv_hot_thr` / `tv_eo_mean_L`, `tv_eo_std_L`, `tv_eo_den`, `tv_rep_iou`).

### `test_preds/crop_cls_emb_folds.parquet` (test only)
key, split, mod, stem, source, cand_id, gt_idx, `s3_fold` (int), emb_0 … emb_31: every test row of crop_cls_probs
once per Stage-3 fold model (that model's Procrustes-aligned features, same PCA).  Their mean is crop_cls_probs'
emb_* (shrunk by imperfect alignment), so Stage 4 predicts once per fold embedding and averages the probabilities.

Checkpoints: `checkpoints/cls_{eo,ir}_crop/{arch}/fold{k}/best.pt` = the SELECTED checkpoint (default
`stage3.ckpt_select: last` = final epoch of the fixed schedule; fold-val metrics are reporting only) (meta: `tab_cols` = ctx_* + thermal_v2 columns in
input order, `tab_tf` transforms; robust standardisation buffers `tab_med` / `tab_scale` in the state dict).
Report: `diagnostics/stage3_report.json` (`fusion_ablation`, `v2_signal`, `tab_hgb`, `v2_tables` per modality).

## Stage 4 — reasons
### `oof/reason_mbr.parquet`, `test_preds/reason_mbr.parquet`
Rows: every candidate with `p_anom >= cfg.stage4.vlm.min_p_anom` (source='cand') and, OOF only, every
anomaly GT (source='gt').
| col | type | note |
|---|---|---|
| key, split, mod, stem, source | str | |
| cand_id, gt_idx | int | |
| label | str | `crack` \| `hotspot` |
| clf_cause_probs, vlm_cause_probs, cause_probs | str | JSON dicts (final = fused; OOF rows: fusion params and classifier temperature cross-fitted on the other folds' OOF GT rows; rows without a VLM output: classifier-only calibrated fusion) |
| reason | str | MBR sentence (`reasonbank.mbr_select`) |
| exp_score | float | expected s under cause_probs |
| argmax_cause | str | |

Checkpoints: `checkpoints/vlm_reason/fold{k}/` (LoRA adapter), `checkpoints/vlm_reason/cause_clf_{mod}_fold{k}.pkl`.

## Stage 5 — decision / submission
Consumes the three tables above + `cache/masks`, scores with `fastscore` (NOT `work/score.py`, which
over-estimates precision slightly on merged boxes) and `reasonbank.make_sent_score()` on
`reasonbank.gt_with_causes(common.load_gt())`.
Writes `configs/stage5_best_params.json`, `submissions/sub_v1_{primary,conservative,cliff_safe}.json`,
`submissions/SHA256SUMS.txt`, `diagnostics/v1_full_report.md`, `diagnostics/worst_cases_vis/`.
