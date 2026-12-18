# -*- coding: utf-8 -*-
"""
FB off-ball shot-quality reconstruction v2 (anti-circular version)
==================================
Label: actual shot outcome (made=1/missed=0) — qSQ is never used in training
Quantity to predict: shot quality = the model's made probability; qSQ (shotQuality) serves only as an evaluation reference
Features: same as v1 (moment of pass + release-time attributes); additionally a 28-feature "pure pass-moment" version
Protocol: C is chosen only on an inner 4-fold CV over the 8 training games; train on 8 games / hold out the last 2
"""
import json, csv, pickle, os
import numpy as np

BASE = os.environ.get('FBQSQ_DATA', 'data')
OUT = os.path.join(BASE, 'out')
CSV_PATH = os.path.join(BASE, 'fb特征_传球时刻_已填充.csv')
REGIONS = ["ra", "key", "middle two", "left corner two", "left wing two", "right corner two",
           "right wing two", "left corner three", "right corner three", "left wing three",
           "right wing three", "middle three", "backcourt", "far"]

rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8-sig")))
mdl = [r for r in rows if r["status"] == "matched" and r["fouled"] == "0" and r["blocked"] == "0"
       and r["qSQ"] != "" and r["has_tracking"] == "1" and r["player_season_zone_fg"] != ""
       and r["contestLevel_ordinal"] != "" and r["passer_pos_x"] != "" and r["distance_shot"] != ""
       and r["shotClock"] != "" and r["region"] in REGIONS]
print(f"Samples: {len(mdl)} shots")

q = np.array([float(r["qSQ"]) for r in mdl]) / 100.0      # qSQ used for evaluation only
y = np.array([int(float(r["outcome"])) for r in mdl])     # training label = made/missed outcome
yq = (q * 100 >= 50).astype(int)
game_dates = {114243: "2025-10-11", 114234: "2025-10-18", 114169: "2025-12-14", 114099: "2026-01-31",
              114086: "2026-02-08", 178442: "2026-03-21", 179612: "2026-04-12", 184439: "2026-04-19",
              188630: "2026-05-03", 191313: "2026-05-29"}
gids = np.array([int(r["gameId"]) for r in mdl])
sg = sorted(set(gids.tolist()), key=lambda g: game_dates[g])
train_games, test_games = sg[:8], sg[8:]

FCONT = ["player_season_zone_fg", "distance", "n_def_5ft", "n_def_3ft", "n_def_10ft", "shooter_speed",
         "nearest_def_dist_tracking", "nearest_def_speed", "shotClock", "def_in_restricted_4ft",
         "def_in_paint_8ft", "passer_pos_x", "passer_pos_y", "distance_shot"]
FEATS = FCONT + ["createdFromPaint", "three", "contested", "contestLevel_ordinal"] + [f"region__{r}" for r in REGIONS]
ABL_FEATS = [c for c in FEATS if c not in ("contestLevel_ordinal", "contested", "distance_shot", "three")]
X = np.column_stack([[float(r[f]) for r in mdl] for f in FEATS])
Xa = np.column_stack([[float(r[f]) for r in mdl] for f in ABL_FEATS])

def sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def fit(X, y, lam):
    n, p = X.shape; w = np.zeros(p)
    for _ in range(60):
        ph = sig(X @ w); W = np.maximum(ph * (1 - ph), 1e-8)
        g = X.T @ (ph - y) / n + 2 * lam * w
        H = X.T @ (X * W[:, None]) / n + 2 * lam * np.eye(p)
        try: dw = np.linalg.solve(H, g)
        except np.linalg.LinAlgError: dw = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= dw
        if np.max(np.abs(dw)) < 1e-9: break
    return w
def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = np.argsort(np.argsort(p)) + 1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def brier(y, p): return float(np.mean((p - y) ** 2))
def acc(y, p): return float(np.mean((p >= 0.5) == y))
def pearson(a, b): return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else np.nan
def spearman(a, b):
    return pearson(np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float))
def prep(Xm, tr_games, va_games):
    trm = np.isin(gids, tr_games); vam = np.isin(gids, va_games)
    mu = Xm[trm].mean(0); sd = Xm[trm].std(0); sd[sd < 1e-9] = 1
    Xtr = Xm[trm].copy(); Xva = Xm[vam].copy()
    Xtr = (Xtr - mu) / sd; Xva = (Xva - mu) / sd
    return Xtr, Xva, trm, vam

def run(Xm, feats, tag):
    print("=" * 72)
    print(f"Model {tag} ({len(feats)} features): label=made outcome, qSQ as evaluation reference only")
    folds4 = [(train_games[:i] + train_games[i + 2:], train_games[i:i + 2]) for i in range(0, 8, 2)]
    best = (None, -1)
    for C in [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]:
        aa = []
        for trg, vag in folds4:
            Xtr, Xva, trm, vam = prep(Xm, trg, vag)
            w = fit(Xtr, y[trm], 0.5 / C)
            aa.append(auc(y[vam], sig(Xva @ w)))
        m = float(np.nanmean(aa))
        print(f"  C={C:>5}: inner validation AUC(made)={m:.4f}")
        if m > best[1]: best = (C, m)
    Cstar = best[0]
    print(f"  Selected C={Cstar}")
    # 5-fold CV (all 10 games, each fold validates on 2 games)
    folds5 = [(sg[2 * k:2 * k + 2]) for k in range(5)]
    cvs, cvs_q = [], []
    for val in folds5:
        trg = [g for g in sg if g not in val]
        Xtr, Xva, trm, vam = prep(Xm, trg, val)
        w = fit(Xtr, y[trm], 0.5 / Cstar)
        pv = sig(Xva @ w)
        cvs.append(auc(y[vam], pv))
        cvs_q.append(auc(yq[vam], pv))
    print(f"  5-fold CV made AUC={np.nanmean(cvs):.4f}±{np.nanstd(cvs):.4f}  per-fold={[round(v,3) for v in cvs]}")
    print(f"  5-fold CV ranking AUC vs qSQ>=50={np.nanmean(cvs_q):.4f}")
    # held-out set
    Xtr, Xte, trm, vam = prep(Xm, train_games, test_games)
    w = fit(Xtr, y[trm], 0.5 / Cstar)
    pte, ptr = sig(Xte @ w), sig(Xtr @ w)
    print(f"  --- Held-out set (last 2 games, {vam.sum()} shots) ---")
    print(f"  Made prediction: AUC={auc(y[vam],pte):.4f}  Brier={brier(y[vam],pte):.4f}  Acc={acc(y[vam],pte):.4f}  (train AUC={auc(y[trm],ptr):.4f})")
    rng = np.random.default_rng(0); n = len(pte); boots = []
    for _ in range(2000):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[vam][idx])) < 2: continue
        boots.append(auc(y[vam][idx], pte[idx]))
    boots = np.array(boots)
    print(f"  Made AUC 95% CI=[{np.percentile(boots,2.5):.4f},{np.percentile(boots,97.5):.4f}]")
    # quality reconstruction evaluation: model output vs qSQ/100 (qSQ was not used in training)
    qte, qtr = q[vam], q[trm]
    mu = Xm[trm].mean(0); sd = Xm[trm].std(0); sd[sd < 1e-9] = 1
    a_, b_ = np.polyfit(ptr, qtr, 1)          # linear calibration on the training set to map p to the qSQ scale
    pte_cal = a_ * pte + b_
    print(f"  --- Quality reconstruction (output vs qSQ/100, test set) ---")
    print(f"  Pearson={pearson(qte,pte):.4f}  Spearman={spearman(qte,pte):.4f}  "
          f"MAE={np.mean(np.abs(pte-qte)):.4f}  RMSE={np.sqrt(np.mean((pte-qte)**2)):.4f}")
    print(f"  After linear calibration: MAE={np.mean(np.abs(pte_cal-qte)):.4f}  RMSE={np.sqrt(np.mean((pte_cal-qte)**2)):.4f}  "
          f"Brier={brier(qte,pte_cal):.4f}")
    print(f"  AUC(qSQ>=50 ranking)={auc(yq[vam],pte):.4f}")
    base_mae = float(np.mean(np.abs(qte - qtr.mean())))
    print(f"  Baseline (train-mean qSQ={qtr.mean()*100:.1f}): MAE={base_mae:.4f}  -> calibrated MAE reduction {1-np.mean(np.abs(pte_cal-qte))/base_mae:.1%}")
    # reference: ranking power of the vendor qSQ itself against made shots (same test set)
    print(f"  [Reference] vendor qSQ ranking vs made outcome: AUC={auc(y[vam],qte):.4f}")
    return dict(feats=feats, C=Cstar, w=w, pte=pte, pte_cal=pte_cal,
                cv_hit=float(np.nanmean(cvs)), test_hit_auc=float(auc(y[vam], pte)),
                pear=pearson(qte, pte), spear=spearman(qte, pte),
                mae_cal=float(np.mean(np.abs(pte_cal - qte))),
                auc_q50=float(auc(yq[vam], pte)), vendor_auc=float(auc(y[vam], qte)),
                mu=mu, sd=sd, cal_a=float(a_), cal_b=float(b_))

res_full = run(X, FEATS, "FB_qSQ_v2 full 32-feature")
res_abl = run(Xa, ABL_FEATS, "FB_qSQ_v2 pure pass-moment 28-feature")

# ---------- Save ----------
np.savetxt(OUT + "/FB_qSQ_v2_test_predictions.csv",
           np.column_stack([[r["shotId"] for r in np.array(mdl)[np.isin(gids, test_games)]],
                            [int(r["gameId"]) for r in np.array(mdl)[np.isin(gids, test_games)]],
                            q[np.isin(gids, test_games)] * 100,
                            y[np.isin(gids, test_games)],
                            res_full["pte"], res_full["pte_cal"] * 100,
                            res_abl["pte"], res_abl["pte_cal"] * 100]),
           delimiter=",", fmt="%s",
           header="shotId,gameId,qSQ,outcome,p_quality_full,p_quality_full_cal,p_quality_abl,p_quality_abl_cal",
           comments="")
with open(OUT + "/FB_qSQ_v2_model.pkl", "wb") as f:
    pickle.dump({"full": res_full, "abl": res_abl,
                 "label": "outcome (qSQ not used in training)", "train_games": train_games,
                 "test_games": test_games}, f)
print(f"\nSaved: FB_qSQ_v2_test_predictions.csv, FB_qSQ_v2_model.pkl")
