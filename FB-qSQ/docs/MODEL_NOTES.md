# Model Notes (English summary)

This project ships two logistic-regression models. Full Chinese reports are in
[`ONBALL_REPORT.md`](ONBALL_REPORT.md) and [`FB_qSQ_report.md`](FB_qSQ_report.md).

## 1. On-ball model — `models/onball_lr_a_nosq.json`

| Item | Value |
|---|---|
| Type | L2-regularised logistic regression, IRLS/Newton solver |
| Features | 36 (shot-moment features; `shotQuality` excluded from both features and target) |
| Label | `outcome` — made = 1, missed = 0 |
| Training | 717 on-ball shots, 10 games; split by game (7 train / 2 val / 1 test) |
| Output | shot quality = P(made) × 100 (0–100 scale) |
| Validation / Test | AUC 0.6152 / 0.6000 · Brier 0.2239 / 0.2469 · LogLoss 0.6379 / 0.6895 · Acc 0.6458 / 0.5352 |

File layout: `features` (36 names), `coef`, `intercept`, `scaler{mean,scale}`, `l2`, `metrics`.

Score a sample:

```python
import json, math
m = json.load(open("models/onball_lr_a_nosq.json"))
z = m["intercept"] + sum(c * (x - mu) / sd for c, x, mu, sd in
      zip(m["coef"], x_vec, m["scaler"]["mean"], m["scaler"]["scale"]))
quality = 100 / (1 + math.exp(-z))
```

## 2. Off-ball model — `models/FB_qSQ_v2_model.pkl`

| Item | Value |
|---|---|
| Type | L2 logistic regression (no sklearn; pure NumPy IRLS) |
| Features | 28 pass-moment features (deployment) / 32 with shot-moment attributes (ablation) |
| Label | qSQ computed by the on-ball model (0–100 continuous target) |
| Samples | 508 catch-and-shoot shots, 10 games; 5-fold GroupKFold by game |
| Output | off-ball qSQ for every attacker, scored at the pass moment |

File layout: `pickle` dict `{"full": {...}, "abl": {...}, ...}`. `abl` is the
deployment model and is fully self-contained:

- `feats` (28 feature names), `w` (28 coefficients on standardised features)
- `mu` / `sd` (training mean / std for standardisation)
- `cal_a` / `cal_b` (linear calibration of P → 0–1 qSQ scale)
- metrics: `cv_hit`, `test_hit_auc`, `pear`, `spear`, `mae_cal`, `auc_q50`, `vendor_auc`

Score a sample (pure NumPy):

```python
import pickle, math, numpy as np
m = pickle.load(open("models/FB_qSQ_v2_model.pkl", "rb"))["abl"]
x = np.asarray(x_vec, float)
z = float(np.sum(m["w"] * (x - m["mu"]) / m["sd"]))
p = 1 / (1 + math.exp(-z))
quality = max(0.0, min(1.0, m["cal_a"] * p + m["cal_b"])) * 100
```

> `full` (32-feature ablation) keeps the same keys except `mu/sd/cal_a/cal_b`
> were not stored in the original export; retraining with
> `build/FB_qSQ_v2_build.py` now saves them for both variants.

## 3. Key metrics (test set, 92 catch-and-shoot shots)

Pearson 0.816 · Spearman 0.747 · MAE 7.1 · RMSE 11.1 (baseline constant MAE 13.6, −47%).
Deployment over 10 games produced 371,243 on-ball frames and 1,551,595
off-ball player-frame quality scores (mean 42.3).
