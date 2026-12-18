# FB Off-Ball Shot Quality Reconstruction Model · Report

**Task**: Based on tracking data, use logistic regression to reconstruct the shot quality qSQ of **off-ball (catch-and-shoot) shots**.
**Label**: qSQ = shot.shotQuality (0–100, vendor-quantified shot quality), taken from the labels of the "separated-out" catch-and-shoot shots (the original wording "on-ball shot" — translated from the original Chinese — was interpreted as a typo for "off-ball/catch-and-shoot shot", i.e., the shots in catch_and_shoot_pre_pass_snapshots that were matched to a pass).
**Features**: taken at **the moment of the pass** (tracking snapshot frame = lastPass.startFrame − 1, i.e., 40 ms before the pass is released @ 25 fps).
**Data**: 615 catch-and-shoot shots (10 ACB 2025-26 games) + acb_2025_26_shot_zones.csv (**current-season** zone shooting percentages, not for these 10 games).

---

## 1. Data and Features

| Step | Count |
|---|---|
| Raw catch-and-shoot shots | 615 |
| Matched to a pass (has a pre-pass snapshot) | 572 |
| Removed fouled 37 / blocked 11 (following the OB/FB pipeline convention) | −48 |
| Removed missing features (no tracking / missing qSQ / missing zone, etc.) | −16 |
| **Modeling sample** | **508 shots** |

- Training = the first 8 games, 416 shots; test = the last 2 games (188630·2026-05-03, 191313·2026-05-29), **92 shots**; chronological split, with no game spanning training/test.
- **Label distribution**: qSQ mean 46.4, median 40.2; share of qSQ ≥ 50 (the league-average quality line) is **22.8%**.
- **32 features** (consistent with fb特征.xlsx):
  - Continuous: player_season_zone_fg (season zone shooting percentage, mapped by zone; name→playerId coverage 508/508), distance (distance to the basket at the moment of the pass), n_def_3/5/10ft, shooter_speed, nearest_def_dist_tracking, nearest_def_speed, shotClock (time remaining at the moment of the pass), def_in_restricted_4ft, def_in_paint_8ft, passer_pos_x/y, distance_shot (release distance)
  - Binary: createdFromPaint, three, contested; ordinal: contestLevel_ordinal (open<light<average<plus<blocked)
  - 14 zone dummy variables; catchAndShoot is constantly 1 and was dropped.
- Note: contestLevel/contested/three/distance_shot come from the shot event (attributes at the moment of release); all other tracking-type features are taken at the moment of the pass.

## 2. Model

Logistic regression (L2 cross-entropy, self-implemented IRLS Newton's method; no sklearn environment), continuous features standardized, GroupKFold (5 folds) selects C=30.
Two label views (same model framework):
- **Binary view**: y = 1[qSQ ≥ 50] (above league-average quality)
- **Soft-label view**: y = qSQ/100 (fractional response; the output is the reconstructed quality, 0–1)

## 3. Cross-validation (GroupKFold 5 folds, by game)

| View | Metrics |
|---|---|
| Binary | AUC = **0.955 ± 0.029**, Brier = 0.067 |
| Soft label | Brier = 0.0121, Pearson = 0.824, Spearman = 0.741, MAE = 0.077 |

## 4. Test-set performance (last 2 games, 92 shots) ★

| View | Metrics |
|---|---|
| Binary (qSQ≥50) | **AUC = 0.980** (bootstrap 95% CI [0.938, 1.000]), Brier = 0.047, accuracy = **95.7%** (all-negative baseline 78.3%), Precision = 0.944, Recall = 0.850 (TP17/FP1/FN3/TN71, positives 20/92) |
| Soft label (reconstructed qSQ) | Brier = 0.0123, **Pearson = 0.816, Spearman = 0.747**, MAE = 0.071 (≈ 7.1 points on the qSQ scale), RMSE = 0.111 |
| Baseline (constant training-mean qSQ=46.5) | Brier = 0.0361, MAE = 0.1355 → model MAE reduced by **47%**, Brier reduced by **66%** |
| Training set (overfitting check) | AUC = 0.961 (consistent with the test-set 0.980; no overfitting) |

> The test set has only 92 shots (2 games); a single split fluctuates a lot; the CV value 0.955 is the more robust level.

### 4.1 Holdout-protocol recomputation (hyperparameters tuned only on the training games; the held-out set takes no part in tuning)

| Protocol | Validation / held-out set | AUC |
|---|---|---|
| Holdout protocol | Inner 4 folds (8 training games only) select C → held-out = last 2 games, 92 shots | **0.9792** (95% CI [0.940, 1.000]; by game 188630: 0.9815 / 191313: 0.9746) |
| GroupKFold(5), per-fold validation set | Fold 1 [114243,114234] | 0.9217 |
| | Fold 2 [114169,114099] | 0.9104 |
| | Fold 3 [114086,178442] | 0.9725 |
| | Fold 4 [179612,184439] | 0.9842 |
| | Fold 5 [188630,191313] | 0.9792 |
| | Mean ± std | **0.9536 ± 0.0311** |
| Three-way split 6/2/2 | Validation = 179612+184439 (101 shots; C=10 selected on the validation set) → test = last 2 games, 92 shots | Validation **0.9826** / Test **0.9792** |

Conclusion: under any validation-set protocol, the AUC stays in 0.95–0.98; the high AUC is not caused by the split protocol or by tuning, and remains the "label–feature same-source" issue described in Section 5b.

## 5. Ablation: only features observable at "the moment of the pass" (28 features)

After removing contestLevel_ordinal, contested, three, distance_shot, which are known only at the moment of release:

| View | Metrics |
|---|---|
| Binary | AUC = **0.920**, accuracy = 0.891 |
| Soft label | Pearson = 0.640, Spearman = 0.550, MAE = 0.105 |

→ Even with no knowledge whatsoever of the defense/distance information at the moment of release, at the moment of the pass alone the model still reconstructs roughly 2/3 of the quality information; adding the release-moment attributes raises it above 0.95 (in practice this information is known only after the release; whether to use it depends on the application scenario).

## 5b. Why is the AUC so high? (Diagnosis)

The high AUC mainly stems from **label–feature same-source (circularity)** — not from a code problem in which the model "peeks at the answer", nor from overfitting:

1. **qSQ itself is computed from these very features**. The main inputs to the vendor's shotQuality are the release distance, the contest level, whether it is a three, and the zone. Correlations: qSQ vs release distance r=−0.75, vs three r=−0.63, vs contest level r=−0.42. Linearly reconstructing qSQ from just the 4 release-moment features [distance_shot, three, contestLevel, contested] already reaches R² = **0.686**.
2. **Logistic regression with only these 4 features**: CV AUC = **0.965**, test AUC = 0.983 — nearly identical to the full 32-feature model (0.955 / 0.980). In other words, nearly all of the full model's performance is contributed by these 4 "inputs to the qSQ formula"; the remaining 28 features add only ~0.01.
3. **The problem itself is near-deterministic**: predicting a smooth, deterministic quality score is far easier than predicting make/miss. The single "not a three" rule alone has AUC 0.89; the "restricted area" rule 0.82. By comparison, the same pipeline predicting outcome (make/miss) achieves only AUC ≈ 0.72, because making a shot involves a large amount of randomness.
4. **Small test set**: 92 shots, 20 positives; 0.980 fluctuates (95% CI [0.938, 1.000]); the CV value 0.955 is more credible.

**Conclusion and usage**:
- If the purpose is to **impute/reconstruct missing qSQ** (the shot already happened but the vendor qSQ is missing) → use the full model; AUC 0.955 is reasonable and to be expected.
- If the purpose is to **assess the quality of an off-ball opportunity before the release** (a live-game scenario) → the "pass-moment features only" model must be used (CV AUC **0.929**, test 0.920); otherwise the post-release information (the final contest level, etc.) would effectively be leaked into the model ahead of time.

## 6. New model v2 (anti-circularity version): qSQ takes no part in training, used only as an evaluation reference ★

Rebuilt under the new specification: **training label = the actual shot outcome (make=1/miss=0); qSQ never appears in training**; the model's output make probability is "the shot quality to be predicted", and qSQ is used only as a reference during evaluation.

| Metric | v2 full 32 features | v2 pure pass-moment 28 features |
|---|---|---|
| 5-fold CV make AUC | 0.746 ± 0.042 | **0.751 ± 0.044** |
| Test make AUC (92 shots) | 0.682 (95% CI [0.565, 0.795]) | 0.686 (95% CI [0.569, 0.801]) |
| Test Brier / Acc | 0.223 / 0.674 | 0.217 / 0.674 |
| Output vs qSQ (test) Pearson / Spearman | 0.536 / 0.503 | 0.529 / 0.468 |
| MAE / RMSE after linear calibration (qSQ scale 0–1) | 0.121 / 0.163 | **0.118** / 0.163 |
| Baseline (training-mean qSQ=46.5) MAE | 0.136 → reduced by **10.7%** after calibration | → reduced by **12.7%** |
| Ranking AUC for qSQ≥50 | 0.910 | 0.919 |
| [Reference] Vendor qSQ ranking AUC for makes | 0.750 (same test set) | 0.750 |

**Interpretation**:
1. After switching to the outcome label, the make AUC returns to the honest 0.68–0.75 range (consistent with the old FB model), and the 0.98 "high AUC" disappears — confirming that the earlier high score was caused by label–feature same-source.
2. The model never saw qSQ; its output correlates with qSQ at Pearson≈0.53, Spearman≈0.47–0.50, and calibrated MAE≈0.12 (about 11–13% better than the constant baseline), and its ranking AUC for "high-quality shots (qSQ≥50)" is ≈0.91 — showing that **training only on true make results can still reconstruct the main ranking of quality**, though the precision is clearly below the circular version (0.82→0.53); this is the true ceiling without circularity.
3. The pure pass-moment version (28 features) is essentially on par with the full-feature version — its make AUC is even slightly higher (0.751 vs 0.746) — the release-moment attributes add no extra help in predicting the "outcome"; the 28-feature version can be used directly for live deployment.
4. The model's ranking power for makes (CV 0.75) is essentially on par with the vendor qSQ's own ranking power for makes (0.750), consistent with the OB model's conclusion.

## 6.1 MSE / MAE evaluation (the final output is a continuous quality score on the qSQ 0–100 scale)

Units: MSE = points², RMSE/MAE = points. Baseline = constant (training-set mean qSQ=46.5).

| Model | CV MSE | CV MAE | Test MSE | Test RMSE | Test MAE | vs baseline MSE↓ | vs baseline MAE↓ |
|---|---|---|---|---|---|---|---|
| **v2 label=make, full 32 features (after linear calibration)** | 216.3±35.0 | 10.65±0.93 | 266.6 | 16.33 | 12.09 | 26.1% | 10.7% |
| **v2 label=make, pure pass-moment 28 features (after linear calibration)** | 223.1±35.3 | 10.79±0.81 | 266.9 | 16.34 | **11.83** | 26.0% | 12.7% |
| v1 soft label qSQ/100, full 32 features | 135.8±6.0 | 8.53±0.16 | **135.0** | **11.62** | **8.35** | **62.6%** | **38.4%** |
| v1 soft label qSQ/100, pure pass-moment 28 features | 172.7±19.0 | 9.48±0.64 | 187.3 | 13.68 | 9.55 | 48.1% | 29.5% |
| Baseline (constant mean qSQ) | 368.8±47.9 | 14.02±1.30 | 360.6 | 18.99 | 13.55 | — | — |

Note: v2's output (make probability) is first linearly calibrated on the training set onto the qSQ scale before the errors are computed; the v1 soft-label model's output is already the quality score. If the goal is to **reproduce the qSQ value as closely as possible**, the v1 soft-label model has smaller error (it was trained directly on qSQ as the label); if the goal is an **honest, circularity-free reconstruction** (qSQ takes no part in training), v2's MAE≈11.8–12.1 points and MSE ≈26% below the baseline represent its true level. See `FB_qSQ_mse_mae.json` for the per-metric details.

## 6.2 Full-sample quality output across the ten games (out-of-fold predictions)

Using the v2 off-ball model, out-of-fold (GroupKFold 5) predictions were made for **all 508 catch-and-shoot shots across the 10 games**; the output is the "reconstructed shot quality" (0–100, linearly calibrated to the qSQ scale within each fold). Full sample: 28-feature version Pearson=0.630, Spearman=0.523, MAE=10.7 points; 32-feature version Pearson=0.645, MAE=10.6 points.

| Game | Date | n | Actual qSQ mean | Predicted mean (28) | Pearson (28) | Pearson (32) | MAE (28) | MAE (32) |
|---|---|---|---|---|---|---|---|---|
| 114243 | 2025-10-11 | 48 | 44.5 | 45.5 | 0.612 | 0.640 | 10.7 | 10.3 |
| 114234 | 2025-10-18 | 46 | 49.7 | 46.1 | 0.631 | 0.661 | 11.6 | 11.0 |
| 114169 | 2025-12-14 | 50 | 46.2 | 46.7 | 0.573 | 0.557 | 9.2 | 9.4 |
| 114099 | 2026-01-31 | 66 | 48.7 | 47.0 | 0.707 | 0.722 | 10.3 | 10.3 |
| 114086 | 2026-02-08 | 50 | 42.8 | 44.9 | 0.551 | 0.591 | 10.3 | 9.8 |
| 178442 | 2026-03-21 | 55 | 45.8 | 45.0 | 0.745 | 0.748 | 9.3 | 9.1 |
| 179612 | 2026-04-12 | 54 | 46.2 | 45.9 | 0.751 | 0.773 | 10.7 | 10.5 |
| 184439 | 2026-04-19 | 47 | 47.4 | 48.0 | 0.604 | 0.615 | 12.0 | 11.9 |
| 188630 | 2026-05-03 | 33 | 44.4 | 47.7 | 0.532 | 0.524 | 10.7 | 11.5 |
| 191313 | 2026-05-29 | 59 | 47.4 | 47.6 | 0.531 | 0.543 | 12.5 | 12.4 |

Per-shot details: `FB_qSQ_10场比赛_无球质量预测.csv` (contains the actual qSQ, the make result, and the predicted quality of both versions).

## 6.3 Per-frame deployment: real-time shot quality of every off-ball offensive player across all ten games

Following the user's semantics: at every minimum time unit (1 frame = 40 ms), score each **off-ball player** on offense with the 28-feature model (assuming he receives the pass right away and shoots directly). Pass state is determined with **vendor pass/touch events** (equivalent to the "ball within 1 meter of the passer" rule, though in this data the ball coordinates carry a systematic offset from the player center points; the event timeline matches the training snapshot frames 99.7%):

- **Ball in hand** (the ball is inside a player's touch interval) → computed in real time every frame;
- **Pass in flight** (ball in flight, within the pass-event interval) → everyone's qSQ is frozen at the value of the last frame before the pass (= pass.startFrame−1, i.e., the training-time "moment of the pass");
- **Catch** (the pass ends, the receiver's touch begins) → real-time computation resumes;
- Shot-flight/loose-ball/dead-ball frames produce no output.

**Pipeline validation**: on the pre-pass snapshot frames of the 92 true catch-and-shoot shots in the last 2 games, the deployed pipeline's score for the shooter differs from the model's test-set prediction by **MAE = 6.9 points** (88/92 frames matched; the residual stems from boundary differences between the geometric zone approximation and the vendor zones).

**Output scale**: 371,243 ball-in-hand frames, 1,551,595 player-frame rows (of which 144,270 pass-frozen rows, 9.3%), quality-score mean 42.3, median 40.8, p90 = 58.6.

**Per-game means**: 114086:42.1｜114099:41.7｜114169:41.5｜114234:43.4｜114243:42.1｜178442:42.3｜179612:41.6｜184439:43.9｜188630:42.3｜191313:42.1 (about 3.4–4.2 × 10⁴ ball-in-hand frames per game).

**Player leaderboard Top 10 (average quality while off-ball)**: Miteo 59.9｜Tavares 55.6｜Olaseni 55.1｜Diop 54.1｜Guerrero 53.9｜Fall 53.9｜Olumuyiwa 52.7｜Soriano 51.9｜Sakho 51.8｜Akobundu 51.5 — all rim-finishing interior players, consistent with the expectation that "near-basket off-ball opportunities have the highest quality"; guards are generally at the bottom (Speight 32.5, Albicy 34.3, etc.).

Files: `FB_qSQ/未持球人逐帧/<gameId>_offball_frames.csv` (one per game, containing a state column: ball_in_hand / pass_frozen), `FB_qSQ_未持球人_逐场汇总.csv`, `FB_qSQ_未持球人_逐帧球员汇总.csv`.

## 7. Top feature weights (v1 binary model)

| Feature | Coefficient | OR |
|---|---|---|
| distance_shot (release distance) | −0.852 | 0.43 |
| three (three-pointer) | −0.812 | 0.44 |
| contestLevel_ordinal (contest level) | −0.659 | 0.52 |
| distance (distance to the basket at the moment of the pass) | −0.350 | 0.70 |
| contested (contested) | −0.274 | 0.76 |
| **player_season_zone_fg (season zone FG%)** | **+0.254** | **1.29** |
| shotClock (time remaining at the moment of the pass) | +0.188 | 1.21 |
| region__ra (restricted area) | +0.214 | 1.24 |

Meaning: the longer the release distance, a three-pointer, and tighter defense → the lower the probability of high quality; **the player's shooting percentage in that zone this season is the number-one positive driver of quality** (consistent with the OB model's conclusion).

## 8. Key assumptions and caveats

1. **Label specification**: in the user's original words, "use only the qSQ of the on-ball shots separated out here as the label" (translated from the original Chinese), "on-ball" is treated as "off-ball (catch-and-shoot)" — in this data only catch-and-shoot shots have a pre-pass snapshot, and the model's target is off-ball shot quality; to adopt a different specification, simply replace the label column and rerun the script.
2. shot_tracking_snapshots(2).json (all 1459 shots) was not used in this task: both the labels and the pass-moment features live in the catch-and-shoot shots file.
3. The feature table is fully filled: 615 rows × 46 columns (including the 43 shots not matched to a pass, whose tracking-type features are left blank; see the status column).

## 9. File list (FB_qSQ/)

- **fb特征_已填充.xlsx** — the original feature table + `数据_传球时刻特征` (615×46) + `测试集预测` (92 shots) + `说明`
- fb特征_传球时刻_已填充.csv — CSV version of the above
- FB_qSQ_build.py — full-pipeline script (feature extraction → modeling → evaluation, rerunnable)
- **FB_qSQ_v2_build.py — the v2 new model (label = make result; qSQ for evaluation only)**
- FB_qSQ_model.pkl — the model (weights, scaling parameters, feature names, metrics)
- **FB_qSQ_v2_model.pkl / FB_qSQ_v2_test_predictions.csv — the v2 model and test-set predictions**
- FB_qSQ_feature_weights.csv — coefficients/ORs of the 32 features
- FB_qSQ_test_predictions.csv — predictions for the 92 test shots
- make_workbook.py — script that generates the xlsx
