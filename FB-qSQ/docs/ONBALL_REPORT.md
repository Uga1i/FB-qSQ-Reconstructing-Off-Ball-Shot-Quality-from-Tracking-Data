# Version A without shotQuality (Version D) · Training and Comparison

## Definitions

Starting from Version A (`make_logit`, 37 features: 36 table features + `shotQuality`), remove `shotQuality` and retrain:

| Item | Content |
|---|---|
| Label | `outcome`: make = 1 / miss = 0 |
| Number of features | **36** |
| Contains shotQuality | **No** (used in neither the features nor the label) |
| Contains player season/zone FG% | **Yes** (`player_season_zone_fg` kept, same as A) |
| Ability-free | **No** (still includes individual player-ability features) |

The data, splits, 5-fold by-game OOF, and L2 tuning procedure are the same as in the previous versions: 717 on-ball samples, train 502 / val 144 / test 71.

Model file: `models/onball_lr_a_nosq.json`.

---

## Metrics

### OOF (717 samples, 5-fold by game)

| Version | AUC | Brier | LogLoss | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|
| A: 36 + shotQuality | 0.6607 | 0.2247 | 0.6420 | 0.6527 | 0.0507 |
| **D: 36, no shotQuality (this version)** | **0.6204** | **0.2342** | **0.6616** | **0.6137** | **0.0336** |
| B: 36, with shotQuality, no player FG | 0.6614 | 0.2246 | 0.6416 | 0.6569 | 0.0558 |
| C: 34, no shotQuality, no player FG | 0.6203 | 0.2342 | 0.6615 | 0.6137 | 0.0331 |

### Validation (144 samples)

| Version | AUC | Brier | LogLoss | Accuracy |
|---|---:|---:|---:|---:|
| A | 0.6823 | 0.2130 | 0.6153 | 0.6736 |
| **D** | **0.6152** | **0.2239** | **0.6379** | **0.6458** |
| C | 0.6120 | 0.2245 | 0.6392 | 0.6389 |

### Test (71 samples, 184439)

| Version | AUC | Brier | LogLoss | Accuracy | ECE |
|---|---:|---:|---:|---:|---:|
| A | **0.6587** | 0.2372 | 0.6709 | 0.5775 | 0.1089 |
| **D** | **0.6000** | **0.2469** | **0.6895** | **0.5352** | **0.0948** |
| C | 0.6056 | 0.2465 | 0.6884 | 0.5352 | 0.0955 |
| B | 0.6587 | 0.2370 | 0.6705 | 0.5915 | 0.0946 |

---

## Interpretation

### 1. Removing shotQuality drops A to C's level

- OOF AUC: A 0.6607 → D **0.6204** (−0.0403)
- Test AUC: A 0.6587 → D **0.6000** (−0.0587)
- OOF Brier: A 0.2247 → D 0.2342 (worse by 0.0095)
- Validation AUC: A 0.6823 → D 0.6152

`shotQuality` is A's main source of information; without it, the 36 context features + player FG can only return to an AUC of about 0.62.

### 2. Player FG does not compensate for the loss of shotQuality

D versus C:

| Metric | D (with player FG) | C (without player FG) |
|---|---:|---:|
| OOF AUC | 0.6204 | 0.6203 |
| OOF Brier | 0.2342 | 0.2342 |
| Test AUC | 0.6000 | 0.6056 |
| Test Brier | 0.2469 | 0.2465 |
| OOF ECE | 0.0336 | 0.0331 |

- OOF is almost identical;
- On test, C is slightly better (AUC +0.0056, Brier −0.0004);
- D carries one extra player-ability feature, yet gains no performance from it.

### 3. D's calibration is fine, but its ranking power is insufficient

- D's OOF ECE of 0.0336 is better than the ~0.05 of A/B;
- The test ECE of 0.0948 is close to C's 0.0955;
- But the AUC is only 0.620 (OOF) / 0.600 (test), meaning the probability levels are fairly stable on average, while the ability to separate good shots from bad ones is insufficient.

---

## Conclusion

- **D is simply "A without shotQuality"**: 36 features, player season/zone FG% kept, no shotQuality.
- Its performance is roughly equal to that of the **ability-free Version C**, but it has one more player-ability feature than C and is slightly worse on test.
- Therefore:
  - If the goal is **performance**: B (with shotQuality, no player FG) is best, A is nearly identical to B; D is clearly worse.
  - If the goal is **strict ability-freeness**: C is better, and simpler than D.
  - If only an "A without shotQuality" control is wanted: D can be kept as a control, but is **not recommended as the main model**.
- In one sentence: **after removing shotQuality, player FG cannot make up the loss; D ≈ C, but D is more complex, still carries player ability, and offers poor cost-effectiveness.**

---

## Files

- `models/onball_lr_a_nosq.json`: Version D model weights
- `splits_lr/train.json` / `val.json` / `test.json`: the same split; D uses `featuresQuality` (36, no shotQuality)
- `build/onball_a_nosq.py`: reproduction script
- `THREE_MODEL_COMPARISON.md`: A/B/C comparison
- `ABILITY_FREE_LR_REPORT.md`: detailed evaluation of C
