# thermal_v3 / Stage-1 validation

Generated 2026-11-22 15:38:14 by `s1v2_thermal.py` (limit: none). Verdict: **WARN**.

Scores are evaluated on the train IR GT modules, `orig` = the gray originals (reference IR_gray), `agc` = the deterministic AGC + ironbow + JPEG copies (reference IR_pseudo).

* `v3_score`: u3_raw = reference level of the mean ECDF level of ['v2_dself', 'v2_zknn', 'v3_zknn_d95', 'v3_hot_excess', 'v2_sat_frac'] in the view's reference (orig: IR_gray, agc: IR_pseudo); u3 = the level after the AUTO fallback; u3_d99 / u3_z95 / u3_hot = the levels of ['v3_d99_n', 'v3_zknn_d95', 'v3_hot_excess']; u_v2 = reference level of the mean level of v2_dself, v2_zknn
* `v2_score`: v1 thermal_v2.v2_score with the v2_dself / v2_zknn ECDF of the same reference
* `auc`: module-level AUROC hotspot vs solar_panel
* `exact`: share of hotspot images whose h top-scored modules are exactly the h hotspots (v1 'top-k')
* `recall_at_k`: hotspots among the h top-scored modules of their image / hotspots
* `topk_recall`: hotspots among the max(h, 2) top-scored modules of their image / hotspots (validate.top_k = 2); the statistic of the AUTO and the target gates
* `ties`: pessimistic (panels before hotspots)

## Gates (section 5.5)

| gate | level | result | value | rule |
|---|---|---|---|---|
| thermal_v3 vs v2 (IR_gray) | AUTO | ok | {"fallback": false, "worse_on": [], "ALL": {"u3_raw": 1.0, "u_v2": 0.9977}, "G02": {"u3_raw": 1.0, "u_v2": 0.9947}} | top-k recall of u3_raw >= top-k recall of u_v2 - 0.01 overall and on G02 |
| thermal_v3 vs v2 (IR_pseudo) | AUTO | ok | {"fallback": false, "worse_on": [], "ALL": {"u3_raw": 0.9595, "u_v2": 0.8941}, "G02": {"u3_raw": 0.9632, "u_v2": 0.9684}} | top-k recall of u3_raw >= top-k recall of u_v2 - 0.01 overall and on G02 |
| thermal_v3 targets | WARN | ok | {"auc": 0.988, "topk_recall": 0.9595, "exact": 0.9206} | AGC copy: AUROC >= 0.985 and top-k recall >= 0.9 |
| AGC contrast | HARD | ok | 56.0 | median iqr_post of eval copies with n_modules >= 28 in [50.0, 65.0] |
| AGC saturation | HARD | ok | {"frac240": 0.0601, "frac250": 0.0253} | all eval copies: mean frac240 in [0.045, 0.075], mean frac250 in [0.012, 0.032] |
| sigma (train_orig) | WARN | ok | 1.0 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| sigma (train_agc) | WARN | ok | 1.0 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| sigma (test_gray) | WARN | ok | 1.0 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| sigma (test_pseudo) | WARN | ok | 1.0 | >= 90 % of scale_src == quads images have sigma_rel (sigma_px / short_med) in [0.9, 1.1] |
| channel amplitude match | HARD | ok | {"ch1_p999": {"train_agc_array_p50": 190.2814, "test_pseudo_p50": 203.6222, "rel_diff": 0.0655}, "ch2_p99_gain_invariance": {"train_agc_array_p50": 30.3525, "train_orig_array_p50": 30.3525, "rel_diff": 0.0}} | train agc copies with n_modules >= 28: median ch1_p999 within 15% of the test-pseudo median AND median ch2_p99 within 15% of the median of their gray originals |
| ch2 content | WARN | FAILED | {"train_agc_array_p50": 30.3525, "test_pseudo_p50": 58.9039, "rel_diff": 0.4847} | median ch2_p99 of those copies within 15% of the test-pseudo median (scene texture, not gain) |
| ch1 head-room | WARN | ok | 203.6222 | test pseudo median ch1_p999 >= 200 |
| warm zone | WARN | ok | 0.5473 | test pseudo median mm_std_post / mm_std_pre <= 0.6 |

Fallback flags (`u3 = max(u3_raw, u_v2)`): `{"IR_gray": false, "IR_pseudo": false, "IR_pseudo_test": false}`

## thermal_v3 vs thermal_v2

### view `orig`

| subset | images | hotspots | score | AUROC | exact | recall@h | top-k recall |
|---|---|---|---|---|---|---|---|
| ALL | 1046 | 444 | v3_score | 0.9952 | 0.9766 | 0.9775 | 1.0000 |
| ALL | 1046 | 444 | u3 | 0.9952 | 0.9766 | 0.9775 | 1.0000 |
| ALL | 1046 | 444 | u3_d99 | 0.9597 | 0.7383 | 0.7477 | 0.9775 |
| ALL | 1046 | 444 | u3_z95 | 0.9583 | 0.7033 | 0.7140 | 0.8266 |
| ALL | 1046 | 444 | u3_hot | 0.9714 | 0.6051 | 0.6194 | 0.8671 |
| ALL | 1046 | 444 | v3_zmax | 0.9789 | 0.7897 | 0.7973 | 0.9865 |
| ALL | 1046 | 444 | v2_score | 0.9948 | 0.9930 | 0.9932 | 0.9977 |
| ALL | 1046 | 444 | u_v2 | 0.9948 | 0.9930 | 0.9932 | 0.9977 |
| ALL | 1046 | 444 | v2_zknn | 0.9877 | 0.8481 | 0.8536 | 0.9752 |
| array(n_modules>=28) | 263 | 193 | v3_score | 0.9983 | 0.9479 | 0.9482 | 1.0000 |
| array(n_modules>=28) | 263 | 193 | u3 | 0.9983 | 0.9479 | 0.9482 | 1.0000 |
| array(n_modules>=28) | 263 | 193 | u3_d99 | 0.9938 | 0.9010 | 0.9016 | 0.9741 |
| array(n_modules>=28) | 263 | 193 | u3_z95 | 0.9674 | 0.3750 | 0.3782 | 0.6062 |
| array(n_modules>=28) | 263 | 193 | u3_hot | 0.9827 | 0.1562 | 0.1606 | 0.7254 |
| array(n_modules>=28) | 263 | 193 | v3_zmax | 0.9975 | 0.9479 | 0.9482 | 0.9689 |
| array(n_modules>=28) | 263 | 193 | v2_score | 0.9981 | 0.9844 | 0.9845 | 0.9948 |
| array(n_modules>=28) | 263 | 193 | u_v2 | 0.9981 | 0.9844 | 0.9845 | 0.9948 |
| array(n_modules>=28) | 263 | 193 | v2_zknn | 0.9941 | 0.6667 | 0.6684 | 0.9482 |
| G01 | 288 | 7 | v3_score | 0.9995 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | u3 | 0.9995 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | u3_d99 | 0.9997 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | u3_z95 | 0.9229 | 0.2857 | 0.2857 | 0.8571 |
| G01 | 288 | 7 | u3_hot | 0.9700 | 0.1429 | 0.1429 | 0.1429 |
| G01 | 288 | 7 | v3_zmax | 0.9826 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | v2_score | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | u_v2 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | v2_zknn | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| G02 | 197 | 190 | v3_score | 0.9994 | 0.9474 | 0.9474 | 1.0000 |
| G02 | 197 | 190 | u3 | 0.9994 | 0.9474 | 0.9474 | 1.0000 |
| G02 | 197 | 190 | u3_d99 | 0.9961 | 0.9053 | 0.9053 | 0.9789 |
| G02 | 197 | 190 | u3_z95 | 0.9673 | 0.3684 | 0.3684 | 0.6000 |
| G02 | 197 | 190 | u3_hot | 0.9806 | 0.1474 | 0.1474 | 0.7211 |
| G02 | 197 | 190 | v3_zmax | 0.9979 | 0.9474 | 0.9474 | 0.9684 |
| G02 | 197 | 190 | v2_score | 0.9996 | 0.9842 | 0.9842 | 0.9947 |
| G02 | 197 | 190 | u_v2 | 0.9996 | 0.9842 | 0.9842 | 0.9947 |
| G02 | 197 | 190 | v2_zknn | 0.9947 | 0.6632 | 0.6632 | 0.9474 |
| G03 | 23 | 31 | v3_score | 0.9989 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | u3 | 0.9989 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | u3_d99 | 0.9705 | 0.6875 | 0.8387 | 0.8387 |
| G03 | 23 | 31 | u3_z95 | 0.9998 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | u3_hot | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | v3_zmax | 0.9970 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | v2_score | 0.9978 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | u_v2 | 0.9978 | 1.0000 | 1.0000 | 1.0000 |
| G03 | 23 | 31 | v2_zknn | 0.9970 | 0.9375 | 0.9677 | 0.9677 |
| G04 | 305 | 216 | v3_score | 0.9994 | 1.0000 | 1.0000 | 1.0000 |
| G04 | 305 | 216 | u3 | 0.9994 | 1.0000 | 1.0000 | 1.0000 |
| G04 | 305 | 216 | u3_d99 | 0.9772 | 0.5860 | 0.5880 | 0.9954 |
| G04 | 305 | 216 | u3_z95 | 0.9806 | 0.9907 | 0.9907 | 1.0000 |
| G04 | 305 | 216 | u3_hot | 0.9848 | 0.9953 | 0.9954 | 1.0000 |
| G04 | 305 | 216 | v3_zmax | 0.9690 | 0.6279 | 0.6296 | 1.0000 |
| G04 | 305 | 216 | v2_score | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| G04 | 305 | 216 | u_v2 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| G04 | 305 | 216 | v2_zknn | 0.9929 | 1.0000 | 1.0000 | 1.0000 |

### view `agc`

| subset | images | hotspots | score | AUROC | exact | recall@h | top-k recall |
|---|---|---|---|---|---|---|---|
| ALL | 1046 | 444 | v3_score | 0.9880 | 0.9206 | 0.9234 | 0.9595 |
| ALL | 1046 | 444 | u3 | 0.9880 | 0.9206 | 0.9234 | 0.9595 |
| ALL | 1046 | 444 | u3_d99 | 0.8982 | 0.6986 | 0.7072 | 0.8626 |
| ALL | 1046 | 444 | u3_z95 | 0.9421 | 0.5771 | 0.5923 | 0.7185 |
| ALL | 1046 | 444 | u3_hot | 0.9575 | 0.5421 | 0.5586 | 0.6419 |
| ALL | 1046 | 444 | v3_zmax | 0.9465 | 0.7150 | 0.7252 | 0.8671 |
| ALL | 1046 | 444 | v2_score | 0.9840 | 0.8808 | 0.8851 | 0.9685 |
| ALL | 1046 | 444 | u_v2 | 0.9537 | 0.7780 | 0.7725 | 0.8941 |
| ALL | 1046 | 444 | v2_zknn | 0.9333 | 0.5561 | 0.5563 | 0.7320 |
| array(n_modules>=28) | 263 | 193 | v3_score | 0.9939 | 0.9115 | 0.9119 | 0.9534 |
| array(n_modules>=28) | 263 | 193 | u3 | 0.9939 | 0.9115 | 0.9119 | 0.9534 |
| array(n_modules>=28) | 263 | 193 | u3_d99 | 0.9887 | 0.8594 | 0.8601 | 0.9482 |
| array(n_modules>=28) | 263 | 193 | u3_z95 | 0.9562 | 0.2552 | 0.2591 | 0.5026 |
| array(n_modules>=28) | 263 | 193 | u3_hot | 0.9302 | 0.0208 | 0.0259 | 0.2124 |
| array(n_modules>=28) | 263 | 193 | v3_zmax | 0.9837 | 0.8177 | 0.8187 | 0.8964 |
| array(n_modules>=28) | 263 | 193 | v2_score | 0.9934 | 0.8438 | 0.8446 | 0.9585 |
| array(n_modules>=28) | 263 | 193 | u_v2 | 0.9891 | 0.8229 | 0.8187 | 0.9534 |
| array(n_modules>=28) | 263 | 193 | v2_zknn | 0.9604 | 0.2344 | 0.2332 | 0.4767 |
| G01 | 288 | 7 | v3_score | 0.9476 | 0.8571 | 0.8571 | 1.0000 |
| G01 | 288 | 7 | u3 | 0.9476 | 0.8571 | 0.8571 | 1.0000 |
| G01 | 288 | 7 | u3_d99 | 0.9115 | 0.4286 | 0.4286 | 0.7143 |
| G01 | 288 | 7 | u3_z95 | 0.9170 | 0.7143 | 0.7143 | 1.0000 |
| G01 | 288 | 7 | u3_hot | 0.8133 | 0.1429 | 0.1429 | 0.1429 |
| G01 | 288 | 7 | v3_zmax | 0.8967 | 0.5714 | 0.5714 | 0.7143 |
| G01 | 288 | 7 | v2_score | 0.8951 | 1.0000 | 1.0000 | 1.0000 |
| G01 | 288 | 7 | u_v2 | 0.8969 | 0.7143 | 0.7143 | 0.8571 |
| G01 | 288 | 7 | v2_zknn | 0.7547 | 0.7143 | 0.7143 | 0.8571 |
| G02 | 197 | 190 | v3_score | 0.9968 | 0.9211 | 0.9211 | 0.9632 |
| G02 | 197 | 190 | u3 | 0.9968 | 0.9211 | 0.9211 | 0.9632 |
| G02 | 197 | 190 | u3_d99 | 0.9951 | 0.8684 | 0.8684 | 0.9579 |
| G02 | 197 | 190 | u3_z95 | 0.9610 | 0.2579 | 0.2579 | 0.5053 |
| G02 | 197 | 190 | u3_hot | 0.9383 | 0.0105 | 0.0105 | 0.2000 |
| G02 | 197 | 190 | v3_zmax | 0.9905 | 0.8263 | 0.8263 | 0.9053 |
| G02 | 197 | 190 | v2_score | 0.9954 | 0.8526 | 0.8526 | 0.9684 |
| G02 | 197 | 190 | u_v2 | 0.9947 | 0.8316 | 0.8316 | 0.9684 |
| G02 | 197 | 190 | v2_zknn | 0.9633 | 0.2368 | 0.2368 | 0.4842 |
| G03 | 23 | 31 | v3_score | 0.9624 | 0.4375 | 0.7097 | 0.7097 |
| G03 | 23 | 31 | u3 | 0.9624 | 0.4375 | 0.7097 | 0.7097 |
| G03 | 23 | 31 | u3_d99 | 0.8077 | 0.3125 | 0.6129 | 0.6129 |
| G03 | 23 | 31 | u3_z95 | 0.9245 | 0.3750 | 0.6774 | 0.6774 |
| G03 | 23 | 31 | u3_hot | 0.9932 | 0.9375 | 0.9677 | 0.9677 |
| G03 | 23 | 31 | v3_zmax | 0.9026 | 0.3125 | 0.6452 | 0.6452 |
| G03 | 23 | 31 | v2_score | 0.9653 | 0.6250 | 0.8065 | 0.8065 |
| G03 | 23 | 31 | u_v2 | 0.8665 | 0.2500 | 0.4194 | 0.4194 |
| G03 | 23 | 31 | v2_zknn | 0.8871 | 0.1875 | 0.3548 | 0.3548 |
| G04 | 305 | 216 | v3_score | 0.9861 | 0.9581 | 0.9583 | 0.9907 |
| G04 | 305 | 216 | u3 | 0.9861 | 0.9581 | 0.9583 | 0.9907 |
| G04 | 305 | 216 | u3_d99 | 0.8518 | 0.5860 | 0.5880 | 0.8194 |
| G04 | 305 | 216 | u3_z95 | 0.9349 | 0.8698 | 0.8704 | 0.9028 |
| G04 | 305 | 216 | u3_hot | 0.9912 | 0.9953 | 0.9954 | 1.0000 |
| G04 | 305 | 216 | v3_zmax | 0.9109 | 0.6512 | 0.6528 | 0.8704 |
| G04 | 305 | 216 | v2_score | 0.9848 | 0.9209 | 0.9213 | 0.9907 |
| G04 | 305 | 216 | u_v2 | 0.9359 | 0.7721 | 0.7731 | 0.8981 |
| G04 | 305 | 216 | v2_zknn | 0.9004 | 0.8605 | 0.8611 | 1.0000 |

### Single features (AUROC / top-k recall, subset ALL)

| feature | orig AUROC | orig top-k | agc AUROC | agc top-k |
|---|---|---|---|---|
| v3_d99_n | 0.9597 | 0.9775 | 0.8982 | 0.8626 |
| v3_d95_n | 0.9049 | 0.7140 | 0.9073 | 0.5946 |
| v3_d90_n | 0.9107 | 0.5676 | 0.9079 | 0.5360 |
| v3_d80_n | 0.9194 | 0.5698 | 0.9094 | 0.5518 |
| v3_zknn_d99 | 0.9825 | 0.9730 | 0.9195 | 0.8491 |
| v3_zknn_d95 | 0.9583 | 0.8266 | 0.9421 | 0.7185 |
| v3_zknn_d90 | 0.9519 | 0.6914 | 0.9321 | 0.6036 |
| v3_zknn_d80 | 0.9415 | 0.6351 | 0.9180 | 0.5923 |
| v3_zglob_d90 | 0.9497 | 0.5676 | 0.9453 | 0.5360 |
| v3_hot_excess | 0.9714 | 0.8671 | 0.9575 | 0.6419 |
| v3_zknn_hot | 0.9719 | 0.8739 | 0.9656 | 0.7387 |
| v3_white_excess | 0.9195 | 0.6036 | 0.8564 | 0.5113 |
| g3_axis_ratio | 0.7718 | 0.2005 | 0.7246 | 0.2230 |
| g3_through_long | 0.9796 | 0.8559 | 0.9332 | 0.5788 |
| g3_through_short | 0.9409 | 0.7005 | 0.9175 | 0.5743 |
| g3_n_blobs_norm | 0.9098 | 0.6239 | 0.8292 | 0.3221 |

### Share of modules with `v2_zknn == 0` (the v2 saturation failure)

| view | hotspot | solar_panel |
|---|---|---|
| orig | 0.0000 | 0.0120 |
| agc | 0.0068 | 0.0270 |

## AGC calibration (eval copies vs the real pseudo-colour test images)

| set | n | IQR pre p50 | IQR p10 | IQR p50 | IQR p90 | k p50 | k2 p50 | frac240 pre | frac240 | frac245 | frac250 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eval_copies_all | 1046 | 41.0000 | 48.0000 | 59.0000 | 68.0000 | 1.4718 | 1.7185 | 0.0659 | 0.0601 | 0.0398 | 0.0253 |
| eval_copies_array(n_modules>=28) | 263 | 24.0000 | 47.0000 | 56.0000 | 66.0000 | 2.2897 | 0.9952 | 0.0735 | 0.0626 | 0.0377 | 0.0224 |
| test_pseudo_real | 200 |  | 44.0000 | 57.5000 | 72.0000 |  |  |  | 0.0595 | 0.0410 | 0.0210 |

Accept ranges: `{"iqr_array": [50.0, 65.0], "frac240": [0.045, 0.075], "frac250": [0.012, 0.032]}`

## Detrend channels per domain (`ir_detrend_validation.json`)

| domain | n | sigma_rel p50 | in range | sigma at max | mask scale | s_norm p50 | ch1_p999 p10 | p50 | p90 | ch2_p99 p50 | mm_std pre | mm_std post | ratio p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train_orig | 1046 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 30.3929 | 173.4915 | 202.9208 | 245.8705 | 53.8030 | 18.5185 | 8.7429 | 0.4852 |
| train_agc | 1046 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 43.7361 | 179.3362 | 198.0899 | 221.7942 | 63.3434 | 29.8945 | 13.1908 | 0.4914 |
| test_gray | 496 | 1.0000 | 1.0000 | 0.0000 | 0.0040 | 26.6864 | 171.9492 | 201.6827 | 241.1880 | 42.9654 | 17.6942 | 7.5789 | 0.4627 |
| test_pseudo | 200 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 42.6242 | 194.8464 | 203.6222 | 215.6374 | 58.9039 | 28.5812 | 14.7789 | 0.5473 |

Amplitude match (train agc arrays vs test pseudo): `{"ch1_p999": {"train_agc_array_p50": 190.2814, "test_pseudo_p50": 203.6222, "rel_diff": 0.0655}, "ch2_p99_gain_invariance": {"train_agc_array_p50": 30.3525, "train_orig_array_p50": 30.3525, "rel_diff": 0.0}, "ch2_p99_content": {"train_agc_array_p50": 30.3525, "test_pseudo_p50": 58.9039, "rel_diff": 0.4847}}`

Warm zone on test pseudo (D16): `{"mm_std_pre_p50": 28.5812, "mm_std_post_p50": 14.7789, "mm_std_ratio_p50": 0.5473, "obb_hit_pct": 46.2242, "n_obb_hit_modules": 1090, "warm_ratio_max": 0.6, "detrend_effective": true}`

## Test-domain marginals (median / P90 per module)

| feature | train_orig p50 | train_orig p90 | train_agc p50 | train_agc p90 | test_gray p50 | test_gray p90 | test_pseudo p50 | test_pseudo p90 |
|---|---|---|---|---|---|---|---|---|
| v3_d99_n | 0.5556 | 1.0500 | 0.5014 | 1.0781 | 0.6333 | 1.1204 | 0.7576 | 1.2273 |
| v3_d95_n | 0.3860 | 0.7382 | 0.3673 | 0.7778 | 0.4359 | 0.7679 | 0.6182 | 1.0417 |
| v3_d90_n | 0.3043 | 0.5882 | 0.3023 | 0.6271 | 0.3438 | 0.6115 | 0.5082 | 0.9074 |
| v3_d80_n | 0.2174 | 0.4167 | 0.2154 | 0.4423 | 0.2353 | 0.4400 | 0.3300 | 0.6596 |
| v3_zknn_d99 | 0.0000 | 3.5109 | 0.0000 | 3.2536 | 0.0000 | 3.0000 | 0.0069 | 2.4000 |
| v3_zknn_d95 | 0.0000 | 3.1500 | 0.0000 | 3.0000 | 0.0000 | 3.0000 | 0.0000 | 2.2500 |
| v3_zknn_d90 | 0.0000 | 3.0000 | 0.0000 | 2.8986 | 0.0000 | 3.0000 | 0.0000 | 2.1667 |
| v3_zknn_d80 | 0.0000 | 2.9412 | 0.0000 | 2.7000 | 0.0000 | 2.8334 | 0.0000 | 2.2500 |
| v3_zglob_d90 | 0.0000 | 3.0000 | 0.0000 | 2.8333 | 0.0000 | 2.5000 | 0.0000 | 1.6789 |
| v3_hot_excess | 0.0000 | 0.0212 | 0.0000 | 0.0520 | 0.0000 | 0.0160 | 0.0000 | 0.0737 |
| v3_zknn_hot | 0.0000 | 2.1053 | 0.0000 | 4.0541 | 0.0000 | 1.5366 | 0.0000 | 4.7551 |
| v3_white_excess | 0.0000 | 0.0000 | 0.0000 | 0.1719 | 0.0000 | 0.0000 | 0.0000 | 0.1760 |
| g3_axis_ratio | 0.0000 | 0.7356 | 0.1437 | 0.7667 | 0.0000 | 0.8185 | 0.0000 | 0.5000 |
| g3_through_long | 0.0000 | 0.1875 | 0.0357 | 0.4688 | 0.0000 | 0.1500 | 0.0000 | 0.6140 |
| g3_through_short | 0.0000 | 0.3889 | 0.0719 | 0.6316 | 0.0000 | 0.2176 | 0.0000 | 0.2571 |
| g3_n_blobs_norm | 0.0000 | 0.4000 | 0.2000 | 0.8000 | 0.0000 | 0.2000 | 0.0000 | 0.4000 |
| v3_zmax | 0.4327 | 4.0541 | 0.3968 | 3.8793 | 0.3592 | 3.9237 | 0.3289 | 2.9519 |
| v3_scale | 26.0000 | 53.0000 | 56.0000 | 66.0000 | 27.0000 | 56.0000 | 62.0000 | 72.0000 |
| v3_p50 | 189.0000 | 217.0000 | 172.0000 | 231.0000 | 160.0000 | 196.0000 | 173.5000 | 211.0000 |
| v3_hot_frac | 0.0003 | 0.0226 | 0.0028 | 0.0712 | 0.0018 | 0.0184 | 0.0023 | 0.1005 |
| v2_zknn | -0.0562 | 2.2000 | -0.0167 | 1.7344 | -0.0914 | 1.9511 | 0.0350 | 1.0883 |
| v2_dself | 19.5000 | 41.7800 | 35.0323 | 73.0896 | 21.0000 | 46.6678 | 49.7000 | 73.9091 |

## Share of test modules at a high level

| reference | u3 >= 0.95 | u3_raw >= 0.95 | u_v2 >= 0.95 | u3 >= 0.98 |
|---|---|---|---|---|
| IR_pseudo | 0.0962 | 0.0962 | 0.0641 | 0.0127 |
| IR_pseudo_test | 0.0500 | 0.0500 | 0.0500 | 0.0200 |
| IR_gray(test gray modules) | 0.0358 | 0.0358 | 0.0425 | 0.0148 |

`IR_pseudo` = the simulated (AGC copy) reference applied to the real pseudo-colour test modules; `IR_pseudo_test` = their own distribution (the one Stage 5 uses), where the share is bounded by construction.
