# -*- coding: utf-8 -*-
"""
FB off-ball shot-quality reconstruction model (qSQ label, logistic regression, features taken at the moment of the pass)
=================================================================
Data:
  1) catch_and_shoot_pre_pass_snapshots(2).json  <- 615 catch-and-shoot attempts, 572 matched to a pass
     Tracking snapshot = 40ms before the pass is released (lastPass.startFrame - 1); features taken from that frame
  2) shot_tracking_snapshots(2).json             <- not needed for this task (labels and features are both in 1)
  3) acb_2025_26_shot_zones.csv                 <- player season zone FG% (this season, not these 10 games)
  4) 花名册对照表_game_data/*.json               <- playerId -> name/team mapping
Labels:
  qSQ = shot.shotQuality (0~100, vendor-quantified shot quality)
  Binary: qSQ>=50 treated as "above league-average quality" (league-average line)
  Soft label: qSQ/100 (fractional response; logistic regression directly reconstructs 0~1 quality)
Model:
  Logistic regression (L2), self-implemented in numpy (batch gradient descent + cross-entropy), continuous features standardized
  Split: games in chronological order, last 2 games = test set (consistent with the existing OB/FB pipelines); GroupKFold 5-fold to choose C
Outputs:
  FB_qSQ/fb特征_已填充.xlsx        Feature table (pass moment) fully populated
  FB_qSQ/FB_qSQ_feature_weights.csv
  FB_qSQ/FB_qSQ_test_predictions.csv
  FB_qSQ/FB_qSQ_model.pkl
  FB_qSQ/FB_qSQ_report.md
"""
import json, glob, csv, unicodedata, math, pickle, os
import numpy as np
from collections import defaultdict, OrderedDict

BASE = os.environ.get('FBQSQ_DATA', 'data')
CSP = BASE + "/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_jh5aehfb2tzc22_3a65/temp/drag/catch_and_shoot_pre_pass_snapshots(2).json"
ZONE_CSV = os.path.join(BASE, "acb_2025_26_shot_zones.csv")
ROSTERS = os.path.join(BASE, "rosters", "*_game_data.json")
OUT = os.path.join(BASE, 'out')
os.makedirs(OUT, exist_ok=True)

RIM_X = 40.5                       # basket x in full-court tracking coordinates (approx, consistent with extract_features.py)
CONTEST_ORD = {"open": 0, "light": 1, "average": 2, "plus": 3, "blocked": 4}

# ================= 1. Rosters + season zone FG% (reuses the OB_build_v2 mapping logic) =================
roster = {}
game_dates = {}
for f in glob.glob(ROSTERS):
    g = json.load(open(f))
    game_dates[g["gameId"]] = g["date"][:10]
    for side in ["homeTeam", "awayTeam"]:
        for p in g[side]["players"]:
            roster[p["playerId"]] = (p["firstName"], p["lastName"], g[side]["teamName"])

def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("'", "").replace("\u2019", "").replace("&#x27;", "").replace("&amp;", "")
    s = s.replace("-", " ")
    return " ".join(s.lower().split())

zone_rows = list(csv.DictReader(open(ZONE_CSV, encoding="utf-8-sig")))
zone_by_norm = defaultdict(list)
for r in zone_rows:
    zone_by_norm[norm(r["球员"])].append(r)

MANUAL = {
    15369: ("sir jabari rice", None), 15630: ("kaodirichi akobundu", None),
    18363: ("jermaine samuels jr", None), 22740: ("nate reuvers", None),
    22895: ("jhivvan jackson", None), 25431: ("andres feliz", None),
    28336: ("otis livingston", None), 28410: ("francis alonso", None),
    34896: ("usman garuba", None), 34982: ("facu campazzo", None),
    35326: ("james webb iii", None), 36019: ("edy tavares", None),
    58436: ("derek needham", None), 59090: ("emanuel cate", None),
    59099: ("ludde hakanson", None), 59101: ("miguel allen", None),
    59116: ("jaime fernandez", "la laguna tenerife"), 59119: ("fran guerra", None),
    59127: ("olek balcerowski", None), 59131: ("pablo almazan", None),
    59133: ("leo meindl", None), 59144: ("jean montero", None),
    59151: ("melwin pantzar", None), 59159: ("lucas maniema", None),
    59161: ("juani marcos", None), 59164: ("joel parra", None),
    59167: ("chumi ortega", None), 59187: ("pepe vildoza", None),
    59188: ("sergi martinez", None), 59189: ("pep busquets", None),
    59191: ("guillem ferrando", None), 59205: ("santi yusta", None),
    59208: ("joaquin rodriguez", None), 59211: ("kostas kostadinov", None),
    59214: ("dani perez", None), 59219: ("beqa burjanadze", None),
    59237: ("nihad djedovic", None), 59246: ("dani gonzalez", None),
    59290: ("juan nunez", None), 59527: ("jaime fernandez", "casademont zaragoza"),
    94471: ("mervedi miteo", None),
}

def resolve_zone_row(pid):
    rp = roster.get(pid)
    if not rp:
        return None
    fn, ln, team = rp
    full = norm(f"{fn} {ln}")
    cands = zone_by_norm.get(full, [])
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        for r in cands:
            if norm(team) in norm(r["球队"]) or norm(r["球队"]) in norm(team):
                return r
    key = MANUAL.get(pid)
    if key:
        nm, tm = key
        cands = zone_by_norm.get(nm, [])
        if tm:
            for r in cands:
                if tm in norm(r["球队"]):
                    return r
        elif len(cands) == 1:
            return cands[0]
    return None

ZONE_COLS = {
    "ra": ("限制区(Zona restringida)-命中", "限制区-出手"),
    "key": ("油漆区(Pintura)-命中", "油漆区-出手"),
    "left corner two": ("中距离·左(Media distancia izq.)-命中", "中距离·左-出手"),
    "left wing two": ("中距离·左(Media distancia izq.)-命中", "中距离·左-出手"),
    "middle two": ("中距离·中(Media distancia centro)-命中", "中距离·中-出手"),
    "right corner two": ("中距离·右(Media distancia der.)-命中", "中距离·右-出手"),
    "right wing two": ("中距离·右(Media distancia der.)-命中", "中距离·右-出手"),
    "left corner three": ("底角三分·左(Triple esquina izq.)-命中", "底角三分·左-出手"),
    "right corner three": ("底角三分·右(Triple esquina der.)-命中", "底角三分·右-出手"),
    "left wing three": ("45°三分·左(Triple ala izq.)-命中", "45°三分·左-出手"),
    "right wing three": ("45°三分·右(Triple ala der.)-命中", "45°三分·右-出手"),
    "middle three": ("弧顶三分(Triple frontal)-命中", "弧顶三分-出手"),
}

def zone_fg(row, m_col, a_col):
    a = int(row.get(a_col) or 0); m = int(row.get(m_col) or 0)
    return (m / a) if a > 0 else None

global_zone_mean = {}
for k in ZONE_COLS:
    m_col, a_col = ZONE_COLS[k]
    vals = [zone_fg(r, m_col, a_col) for r in zone_rows]
    vals = [v for v in vals if v is not None]
    global_zone_mean[k] = float(np.mean(vals)) if vals else 0.5

row_cache = {}
def get_season_zone_fg(pid, region):
    zc = ZONE_COLS.get(region)
    if pid not in row_cache:
        row_cache[pid] = resolve_zone_row(pid)
    r = row_cache[pid]
    if r is None:
        return global_zone_mean.get(region, 0.5) if zc else 0.5
    if zc:
        m_col, a_col = zc
        v = zone_fg(r, m_col, a_col)
        if v is not None:
            return v
    ov = zone_fg(r, "总命中", "总出手")
    if ov is not None:
        return ov
    return global_zone_mean.get(region, 0.5) if zc else 0.5

# ================= 2. Extract 'moment-of-pass' features =================
def b2i(v):
    return 1 if v is True else (0 if v is False else None)

REGIONS = ["ra", "key", "middle two", "left corner two", "left wing two", "right corner two",
           "right wing two", "left corner three", "right corner three", "left wing three",
           "right wing three", "middle three", "backcourt", "far"]

def extract(rec):
    sh = rec["shot"]
    r = OrderedDict()
    r["shotId"] = sh.get("id")
    r["gameId"] = sh.get("gameId")
    r["period"] = sh.get("period")
    r["shooterId"] = sh.get("shooterId")
    rp = roster.get(sh.get("shooterId"))
    r["shooter_name"] = f"{rp[0]} {rp[1]}" if rp else ""
    r["shooter_team"] = rp[2] if rp else ""
    r["passerId"] = (rec.get("lastPass") or {}).get("passerId")
    r["status"] = rec.get("status")
    # ---- Labels ----
    r["qSQ"] = sh.get("shotQuality")
    r["outcome"] = b2i(sh.get("outcome"))
    # ---- shot event attributes (region/three-pointer/contest level etc., from the shot dict) ----
    r["region"] = sh.get("region")
    r["three"] = b2i(sh.get("three"))
    r["contestLevel_ordinal"] = CONTEST_ORD.get(sh.get("contestLevel"))
    r["contested"] = b2i(sh.get("contested"))
    r["createdFromPaint"] = b2i(sh.get("createdFromPaint"))
    r["catchAndShoot"] = b2i(sh.get("catchAndShoot"))
    r["fouled"] = b2i(sh.get("fouled"))
    r["blocked"] = b2i(sh.get("blocked"))
    r["distance_shot"] = sh.get("distance")                 # distance to basket at release
    r["shot_game_clock"] = sh.get("startGameClock")         # game-clock time when the shooter shoots
    r["shotClock_shot"] = sh.get("shotClock")
    for reg in REGIONS:
        r[f"region__{reg}"] = 1 if sh.get("region") == reg else 0
    # ---- Tracking features at the moment of the pass ----
    tr = rec.get("tracking")
    lp = rec.get("lastPass") or {}
    trf = {k: None for k in ["distance", "n_def_5ft", "n_def_3ft", "n_def_10ft",
                             "shooter_speed", "nearest_def_dist_tracking", "nearest_def_speed",
                             "shotClock", "def_in_restricted_4ft", "def_in_paint_8ft",
                             "passer_pos_x", "passer_pos_y", "pass_game_clock"]}
    ok = False
    if tr and tr.get("homePlayers") and tr.get("awayPlayers"):
        sid = sh.get("shooterId")
        shooter, off_side = None, None
        for pl in tr["homePlayers"]:
            if pl.get("playerId") == sid:
                shooter, off_side = pl, "home"; break
        if shooter is None:
            for pl in tr["awayPlayers"]:
                if pl.get("playerId") == sid:
                    shooter, off_side = pl, "away"; break
        if shooter is not None:
            ok = True
            defenders = tr["awayPlayers"] if off_side == "home" else tr["homePlayers"]
            sx, sy = shooter["xyz"][0], shooter["xyz"][1]
            defs = [(p["xyz"][0], p["xyz"][1], p.get("speed", 0.0)) for p in defenders]
            dists = sorted((math.hypot(dx - sx, dy - sy), sp) for dx, dy, sp in defs)
            rim_x = RIM_X if sx >= 0 else -RIM_X
            trf["distance"] = round(math.hypot(sx - rim_x, sy), 3)          # distance to basket at the pass moment
            trf["shooter_speed"] = round(shooter.get("speed", 0.0), 3)
            trf["nearest_def_dist_tracking"] = round(dists[0][0], 3)
            trf["nearest_def_speed"] = round(dists[0][1], 3)
            trf["n_def_3ft"] = sum(1 for d, _ in dists if d <= 3)
            trf["n_def_5ft"] = sum(1 for d, _ in dists if d <= 5)
            trf["n_def_10ft"] = sum(1 for d, _ in dists if d <= 10)
            trf["def_in_paint_8ft"] = sum(1 for dx, dy, _ in defs if math.hypot(dx - rim_x, dy) <= 8)
            trf["def_in_restricted_4ft"] = sum(1 for dx, dy, _ in defs if math.hypot(dx - rim_x, dy) <= 4)
            trf["shotClock"] = round(tr.get("shotClock"), 3) if tr.get("shotClock") is not None else None
            trf["pass_game_clock"] = tr.get("gameClock")
            pid_p = lp.get("passerId")
            ppl = None
            for pl in tr["homePlayers"] + tr["awayPlayers"]:
                if pl.get("playerId") == pid_p:
                    ppl = pl; break
            if ppl is not None:
                trf["passer_pos_x"] = round(ppl["xyz"][0], 3)
                trf["passer_pos_y"] = round(ppl["xyz"][1], 3)
            elif lp.get("passerLoc") is not None:
                trf["passer_pos_x"] = round(lp["passerLoc"][0], 3)
                trf["passer_pos_y"] = round(lp["passerLoc"][1], 3)
    r.update(trf)
    r["has_tracking"] = 1 if ok else 0
    # ---- Season zone FG% (this season, not these 10 games) ----
    if sh.get("shooterId") is not None:
        r["player_season_zone_fg"] = get_season_zone_fg(sh["shooterId"], sh.get("region"))
    else:
        r["player_season_zone_fg"] = None
    return r

d = json.load(open(CSP))
rows = [extract(rec) for rec in d["shots"]]
print(f"Total shots: {len(rows)}, matched: {sum(1 for r in rows if r['status']=='matched')}")

# ================= 3. Populate the feature table (CSV + XLSX) =================
KEY_COLS = ["shotId", "gameId", "period", "shooterId", "shooter_name", "shooter_team",
            "passerId", "status", "region"]
SHOT_COLS = ["three", "contestLevel_ordinal", "contested", "createdFromPaint", "catchAndShoot",
             "fouled", "blocked", "distance_shot", "shot_game_clock", "shotClock_shot",
             "player_season_zone_fg"] + [f"region__{r}" for r in REGIONS]
TRK_COLS = ["distance", "n_def_5ft", "n_def_3ft", "n_def_10ft", "shooter_speed",
            "nearest_def_dist_tracking", "nearest_def_speed", "shotClock",
            "def_in_restricted_4ft", "def_in_paint_8ft",
            "passer_pos_x", "passer_pos_y", "pass_game_clock", "has_tracking"]
LABEL_COLS = ["qSQ", "outcome"]
ALL_COLS = KEY_COLS + SHOT_COLS + TRK_COLS + LABEL_COLS

csv_path = os.path.join(OUT, "fb特征_传球时刻_已填充.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=ALL_COLS)
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r[k] is None else r[k]) for k in ALL_COLS})
print(f"Feature table written: {csv_path} ({len(rows)} rows x {len(ALL_COLS)} cols)")

# ================= 4. Modeling sample selection =================
mdl = [r for r in rows
       if r["status"] == "matched"
       and r["fouled"] == 0 and r["blocked"] == 0
       and r["qSQ"] is not None and r["region"] in REGIONS
       and r["has_tracking"] == 1
       and r["player_season_zone_fg"] is not None
       and r["contestLevel_ordinal"] is not None
       and r["passer_pos_x"] is not None]
print(f"Modeling samples: {len(mdl)} shots")

MOD_CONT = ["player_season_zone_fg", "distance", "n_def_5ft", "n_def_3ft", "n_def_10ft",
            "shooter_speed", "nearest_def_dist_tracking", "nearest_def_speed", "shotClock",
            "def_in_restricted_4ft", "def_in_paint_8ft", "passer_pos_x", "passer_pos_y",
            "distance_shot"]
MOD_BIN = ["createdFromPaint", "three", "contested"]
MOD_ORD = ["contestLevel_ordinal"]
MOD_DUM = [f"region__{r}" for r in REGIONS]
FEATS = MOD_CONT + MOD_BIN + MOD_ORD + MOD_DUM
mdl = [r for r in mdl if all(r[c] is not None for c in FEATS)]
print(f"Feature count: {len(FEATS)}, complete-feature samples: {len(mdl)} shots")
for c in FEATS:
    miss = sum(1 for r in mdl if r[c] is None)
    if miss:
        print(f"  [{c}] missing {miss} rows")

X = np.array([[float(r[c]) for c in FEATS] for r in mdl], dtype=float)
q = np.array([float(r["qSQ"]) for r in mdl])
y_bin = (q >= 50.0).astype(int)
y_soft = q / 100.0
gids = np.array([r["gameId"] for r in mdl])

sg = sorted(set(gids.tolist()), key=lambda g: game_dates.get(g, "9999"))
test_games = set(sg[-2:])
train_games = [g for g in sg if g not in test_games]
tm = np.array([g in train_games for g in gids])
print(f"Game order: {[(g, game_dates.get(g)) for g in sg]}")
print(f"Train {int(tm.sum())} shots (8 games) / Test {int((~tm).sum())} shots (last 2 games: {sorted(test_games)})")
print(f"Label: qSQ mean={q.mean():.1f}, median={np.median(q):.1f}, qSQ>=50 fraction={y_bin.mean():.3f}")

# ================= 5. Logistic regression (numpy gradient descent, L2) =================
def standardize_fit(Xtr, cont_idx):
    mu = Xtr[:, cont_idx].mean(axis=0); sd = Xtr[:, cont_idx].std(axis=0)
    sd[sd < 1e-9] = 1.0
    return mu, sd

def standardize_apply(X, cont_idx, mu, sd):
    X2 = X.copy()
    X2[:, cont_idx] = (X[:, cont_idx] - mu) / sd
    return X2

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

def logreg_fit(Xa, y, lam, max_iter=60, tol=1e-9):
    """Logistic regression with L2, IRLS (Newton-Raphson), numerically stable."""
    n, p = Xa.shape
    w = np.zeros(p)
    for _ in range(max_iter):
        z = np.clip(Xa @ w, -30, 30)
        phat = sigmoid(z)
        W = np.maximum(phat * (1 - phat), 1e-8)
        g = Xa.T @ (phat - y) / n + 2.0 * lam * w
        XW = Xa * W[:, None]
        H = Xa.T @ XW / n + 2.0 * lam * np.eye(p)
        try:
            dw = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            dw = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= dw
        if float(np.max(np.abs(dw))) < tol:
            break
    return w

def auc_score(y, p):
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = np.argsort(np.argsort(p)) + 1
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

def brier(y, p):
    return float(np.mean((p - y) ** 2))

def acc(y, p):
    return float(np.mean((p >= 0.5) == y))

def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 else np.nan

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return pearson(ra, rb)

CONT_IDX = [FEATS.index(c) for c in MOD_CONT]

def fold_split(games_sorted, k):
    """games_sorted: 10 games in chronological order -> 5 folds, each fold holds out 2 games (equivalent to GroupKFold(5))."""
    folds = []
    for kk in range(5):
        val = set(games_sorted[2 * kk:2 * kk + 2])
        tr = [g for g in games_sorted if g not in val]
        folds.append((tr, val))
    return folds

# ---- C (regularization) selection: CV AUC on the binary label ----
folds = fold_split(sg, 5)
best_c, best_auc = 1.0, -1.0
print("\nC selection (lam = 0.5/C):")
for C in [0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]:
    lam = 0.5 / C
    aucs = []
    for tr_g, va_g in folds:
        trm = np.isin(gids, list(tr_g)); vam = np.isin(gids, list(va_g))
        mu, sd = standardize_fit(X[trm], CONT_IDX)
        Xtr = standardize_apply(X[trm], CONT_IDX, mu, sd)
        Xva = standardize_apply(X[vam], CONT_IDX, mu, sd)
        w = logreg_fit(Xtr, y_bin[trm], lam)
        aucs.append(auc_score(y_bin[vam], sigmoid(Xva @ w)))
    a = float(np.mean(aucs))
    print(f"  C={C}: CV AUC={a:.4f}")
    if a > best_auc:
        best_auc, best_c = a, C
print(f"Best C={best_c} (CV AUC={best_auc:.4f})")
lam_best = 0.5 / best_c

# ---- Full GroupKFold(5) CV: binary + soft label ----
cv_bin, cv_brier_bin, cv_brier_soft, cv_pear, cv_spear, cv_mae = [], [], [], [], [], []
for tr_g, va_g in folds:
    trm = np.isin(gids, list(tr_g)); vam = np.isin(gids, list(va_g))
    mu, sd = standardize_fit(X[trm], CONT_IDX)
    Xtr = standardize_apply(X[trm], CONT_IDX, mu, sd)
    Xva = standardize_apply(X[vam], CONT_IDX, mu, sd)
    wb = logreg_fit(Xtr, y_bin[trm], lam_best)
    pb = sigmoid(Xva @ wb)
    ws = logreg_fit(Xtr, y_soft[trm], lam_best)
    ps = sigmoid(Xva @ ws)
    cv_bin.append(auc_score(y_bin[vam], pb))
    cv_brier_bin.append(brier(y_bin[vam], pb))
    cv_brier_soft.append(brier(y_soft[vam], ps))
    cv_pear.append(pearson(y_soft[vam], ps))
    cv_spear.append(spearman(y_soft[vam], ps))
    cv_mae.append(float(np.mean(np.abs(ps - y_soft[vam]))))
print(f"\nGroupKFold(5) CV: AUC={np.mean(cv_bin):.4f}±{np.std(cv_bin):.4f}  "
      f"Brier(binary)={np.mean(cv_brier_bin):.4f}")
print(f"Soft-label CV: Brier={np.mean(cv_brier_soft):.4f}  Pearson={np.mean(cv_pear):.4f}  "
      f"Spearman={np.mean(cv_spear):.4f}  MAE={np.mean(cv_mae):.4f}")

# ---- Train / test ----
mu, sd = standardize_fit(X[tm], CONT_IDX)
Xtr = standardize_apply(X[tm], CONT_IDX, mu, sd)
Xte = standardize_apply(X[~tm], CONT_IDX, mu, sd)
w_bin = logreg_fit(Xtr, y_bin[tm], lam_best)
w_soft = logreg_fit(Xtr, y_soft[tm], lam_best)
p_bin_tr = sigmoid(Xtr @ w_bin); p_bin_te = sigmoid(Xte @ w_bin)
p_soft_tr = sigmoid(Xtr @ w_soft); p_soft_te = sigmoid(Xte @ w_soft)
yte, ytr = y_bin[~tm], y_bin[tm]
qte, qtr = y_soft[~tm], y_soft[tm]

print(f"\n=== Test set (last 2 games, {len(yte)} shots) ===")
print(f"Binary (qSQ>=50): AUC={auc_score(yte,p_bin_te):.4f}  Brier={brier(yte,p_bin_te):.4f}  "
      f"Acc={acc(yte,p_bin_te):.4f}  (train AUC={auc_score(ytr,p_bin_tr):.4f})")
print(f"Soft-label (reconstructed qSQ): Brier={brier(qte,p_soft_te):.4f}  Pearson={pearson(qte,p_soft_te):.4f}  "
      f"Spearman={spearman(qte,p_soft_te):.4f}  MAE={np.mean(np.abs(p_soft_te-qte)):.4f}  "
      f"RMSE={np.sqrt(np.mean((p_soft_te-qte)**2)):.4f}")
base_brier_soft = brier(qte, np.full(len(qte), qtr.mean()))
base_mae = float(np.mean(np.abs(qte - qtr.mean())))
print(f"Baseline (train-mean qSQ={qtr.mean()*100:.1f}): test Brier={base_brier_soft:.4f}  MAE={base_mae:.4f}")

# ---- Ablation: only pass-moment-observable features (drop contestLevel/contested/distance/three, which are only known at release) ----
ABL_DROP = ["contestLevel_ordinal", "contested", "distance_shot", "three"]
abl_feats = [c for c in FEATS if c not in ABL_DROP]
abl_cont_idx = [abl_feats.index(c) for c in MOD_CONT if c not in ABL_DROP]
Xa = np.array([[float(r[c]) for c in abl_feats] for r in mdl], dtype=float)
mu2, sd2 = standardize_fit(Xa[tm], abl_cont_idx)
Xtr2 = standardize_apply(Xa[tm], abl_cont_idx, mu2, sd2)
Xte2 = standardize_apply(Xa[~tm], abl_cont_idx, mu2, sd2)
w2 = logreg_fit(Xtr2, y_bin[tm], lam_best)
w2s = logreg_fit(Xtr2, y_soft[tm], lam_best)
p2 = sigmoid(Xte2 @ w2); p2s = sigmoid(Xte2 @ w2s)
print(f"\n=== Ablation: pass-moment-observable features only ({len(abl_feats)} features, dropped {ABL_DROP}) ===")
print(f"Binary (qSQ>=50): AUC={auc_score(yte,p2):.4f}  Brier={brier(yte,p2):.4f}  Acc={acc(yte,p2):.4f}")
print(f"Soft-label: Brier={brier(qte,p2s):.4f}  Pearson={pearson(qte,p2s):.4f}  "
      f"Spearman={spearman(qte,p2s):.4f}  MAE={np.mean(np.abs(p2s-qte)):.4f}")

# ================= 6. Outputs =================
coef = []
for i, c in enumerate(FEATS):
    coef.append({"feature": c, "coefficient_binary": float(w_bin[i]),
                 "odds_ratio_binary": float(np.exp(w_bin[i])),
                 "coefficient_soft": float(w_soft[i])})
with open(os.path.join(OUT, "FB_qSQ_feature_weights.csv"), "w", newline="", encoding="utf-8-sig") as f:
    wcsv = csv.DictWriter(f, fieldnames=["feature", "coefficient_binary", "odds_ratio_binary", "coefficient_soft"])
    wcsv.writeheader()
    for r in sorted(coef, key=lambda x: -abs(x["coefficient_binary"])):
        wcsv.writerow(r)
print("\nFeature weights Top 10 (binary model):")
for r in sorted(coef, key=lambda x: -abs(x["coefficient_binary"]))[:10]:
    print(f"  {r['feature']:<30} {r['coefficient_binary']:+.3f}")

with open(os.path.join(OUT, "FB_qSQ_test_predictions.csv"), "w", newline="", encoding="utf-8-sig") as f:
    pcsv = csv.writer(f)
    pcsv.writerow(["shotId", "gameId", "shooterId", "region", "qSQ", "qSQ_bin", "p_high_quality", "qSQ_reconstructed"])
    for i, r in enumerate(np.array(mdl)[~tm]):
        pcsv.writerow([r["shotId"], r["gameId"], r["shooterId"], r["region"],
                       round(qte[i] * 100, 1), int(yte[i]),
                       round(p_bin_te[i], 4), round(p_soft_te[i] * 100, 1)])

model_data = {
    "name": "FB_qSQ_reconstruction",
    "w_binary": w_bin, "w_soft": w_soft, "mu": mu, "sd": sd,
    "feature_names": FEATS, "continuous_cols": MOD_CONT, "binary_cols": MOD_BIN,
    "ordinal_cols": MOD_ORD, "region_dummies": MOD_DUM,
    "train_games": train_games, "test_games": sorted(test_games), "C": best_c,
    "label": "qSQ (shotQuality 0-100); binary: qSQ>=50; soft: qSQ/100",
    "metrics_test_binary": {"auc": float(auc_score(yte, p_bin_te)), "brier": float(brier(yte, p_bin_te)),
                            "acc": float(acc(yte, p_bin_te)), "n": int(len(yte))},
    "metrics_test_soft": {"brier": float(brier(qte, p_soft_te)), "pearson": pearson(qte, p_soft_te),
                          "spearman": spearman(qte, p_soft_te),
                          "mae": float(np.mean(np.abs(p_soft_te - qte))),
                          "rmse": float(np.sqrt(np.mean((p_soft_te - qte) ** 2)))},
    "baseline_soft": {"brier": base_brier_soft, "mae": base_mae},
    "data_source": "catch_and_shoot_pre_pass_snapshots(2).json + acb_2025_26_shot_zones.csv",
}
with open(os.path.join(OUT, "FB_qSQ_model.pkl"), "wb") as f:
    pickle.dump(model_data, f)
print(f"\nAll outputs saved to {OUT}")
