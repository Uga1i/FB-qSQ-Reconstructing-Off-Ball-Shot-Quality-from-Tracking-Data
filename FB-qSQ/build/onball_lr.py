"""On-ball logistic regression from the user's 36-feature table.

Only the two provided JSON snapshots and the provided ACB zone CSV are used.
No synthetic rows, no web data.

Two logistic-link models are exported:
  1) make_logit      : target = outcome (1 made / 0 missed); shotQuality is a feature
  2) quality_logit   : target = shotQuality / 100; standard logistic-link (fractional logit)
  3) make_logit_nosq : ablation without shotQuality
"""
import json, os, sys, math
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BUILD)
from features import HOOP, build_frame

DATA_DIR = os.environ.get('FBQSQ_DATA', 'data')
SNAP = os.path.join(DATA_DIR, 'shot_tracking_snapshots.json')
CSV = os.path.join(DATA_DIR, 'acb_2025_26_shot_zones.csv')

FEATURES36 = [
    'player_season_zone_fg',
    'region__middle_three', 'assistOpp', 'region__ra', 'region__middle_two',
    'distance', 'n_def_5ft', 'contestLevel_ordinal', 'createdFromPaint', 'three',
    'region__key', 'ball_z', 'catchAndShoot', 'region__right_corner_three',
    'region__backcourt', 'region__right_wing_two', 'region__right_wing_three',
    'ball_speed', 'region__left_corner_two', 'late_clock', 'region__left_wing_three',
    'region__left_wing_two', 'shooter_speed', 'dribblesBefore',
    'nearest_def_dist_tracking', 'region__far', 'n_def_3ft', 'contested',
    'n_def_10ft', 'period', 'region__left_corner_three', 'region__right_corner_two',
    'nearest_def_speed', 'shotClock', 'def_in_restricted_4ft', 'def_in_paint_8ft',
]
MAIN_FEATURES = FEATURES36 + ['shotQuality']
REGIONS = {
    'ra': 'region__ra', 'key': 'region__key',
    'middle three': 'region__middle_three', 'middle two': 'region__middle_two',
    'left wing three': 'region__left_wing_three', 'right wing three': 'region__right_wing_three',
    'left wing two': 'region__left_wing_two', 'right wing two': 'region__right_wing_two',
    'left corner three': 'region__left_corner_three', 'right corner three': 'region__right_corner_three',
    'left corner two': 'region__left_corner_two', 'right corner two': 'region__right_corner_two',
    'backcourt': 'region__backcourt', 'far': 'region__far',
}
ZONE_GROUP = {
    'ra': 'ra', 'key': 'paint',
    'middle three': 'top3', 'middle two': 'mid',
    'left wing three': 'wing3', 'right wing three': 'wing3',
    'left wing two': 'mid', 'right wing two': 'mid',
    'left corner three': 'corner3', 'right corner three': 'corner3',
    'left corner two': 'mid', 'right corner two': 'mid',
    'backcourt': 'overall', 'far': 'overall',
}
CONTEST = {'open': 0, 'light': 1, 'average': 2, 'plus': 3, 'blocked': 4}


def csv_prior():
    df = pd.read_csv(CSV)
    groups = {'ra': '限制区', 'paint': '油漆区', 'mid': '中距离',
              'corner3': '底角三分', 'wing3': '45°三分', 'top3': '弧顶三分'}
    out = {}
    for name, token in groups.items():
        hit = [c for c in df.columns if token in c and '-命中' in c and '率' not in c]
        att = [c for c in df.columns if token in c and '-出手' in c]
        h, a = float(df[hit].sum().sum()), float(df[att].sum().sum())
        out[name] = round(h / a, 6) if a else 0.45
    h, a = float(df['总命中'].sum()), float(df['总出手'].sum())
    out['overall'] = round(h / a, 6) if a else 0.45
    return out


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def extract(rec):
    sh = rec['shot']
    if sh.get('catchAndShoot'):
        return None, 'catch_and_shoot'
    if sh.get('fouled'):
        return None, 'fouled'
    if sh.get('shotQuality') is None:
        return None, 'missing_shotQuality'
    if sh.get('outcome') is None or not sh.get('location'):
        return None, 'missing_label_or_location'
    built = build_frame(rec, 'shooterId')
    if built is None:
        return None, 'frame_missing'
    team, opp, ball, shooter, side, tr = built
    if any(not math.isfinite(p['xyz'][0]) or not math.isfinite(p['xyz'][1]) for p in team + opp):
        return None, 'bad_xy'
    dx, dy = shooter['xyz'][0] - HOOP[0], shooter['xyz'][1] - HOOP[1]
    dist = math.hypot(dx, dy)
    if dist <= 0 or dist > 60:
        return None, 'bad_distance'
    ds = []
    for q in opp:
        d = math.hypot(shooter['xyz'][0] - q['xyz'][0], shooter['xyz'][1] - q['xyz'][1])
        ds.append((d, q))
    ds.sort(key=lambda z: z[0])
    nd, nq = ds[0] if ds else (40.0, None)
    n3 = sum(1 for d, _ in ds if d <= 3)
    n5 = sum(1 for d, _ in ds if d <= 5)
    n10 = sum(1 for d, _ in ds if d <= 10)
    d_rim4 = sum(1 for q in opp if math.hypot(q['xyz'][0] - HOOP[0], q['xyz'][1] - HOOP[1]) <= 4)
    d_paint8 = sum(1 for q in opp if math.hypot(q['xyz'][0] - HOOP[0], q['xyz'][1] - HOOP[1]) <= 8)
    region = sh.get('region')
    row = dict(
        shotId=sh['id'], gameId=sh['gameId'], shooterId=sh['shooterId'],
        period=int(sh['period']), region=region, zoneGroup=ZONE_GROUP.get(region, 'overall'),
        outcome=1 if sh['outcome'] else 0, shotQuality=float(sh['shotQuality']),
        three=1 if sh.get('three') else 0, catchAndShoot=1 if sh.get('catchAndShoot') else 0,
        assistOpp=1 if sh.get('assistOpp') else 0, createdFromPaint=1 if sh.get('createdFromPaint') else 0,
        contested=1 if sh.get('contested') else 0,
        contestLevel_ordinal=CONTEST.get(sh.get('contestLevel'), 2),
        distance=float(dist), n_def_3ft=n3, n_def_5ft=n5, n_def_10ft=n10,
        nearest_def_dist_tracking=float(nd), nearest_def_speed=float(nq['speed'] if nq else 0),
        def_in_restricted_4ft=d_rim4, def_in_paint_8ft=d_paint8,
        shooter_speed=float(shooter.get('speed') or 0),
        ball_z=float(ball['xyz'][2]) if ball else 0.0,
        ball_speed=float(ball.get('speed') or 0) if ball else 0.0,
        dribblesBefore=float(sh.get('dribblesBefore') or 0),
        shotClock=float(sh.get('shotClock') if sh.get('shotClock') is not None else 14),
        late_clock=1 if (sh.get('shotClock') is not None and sh['shotClock'] <= 4) else 0,
        player_season_zone_fg=0.0,
    )
    return row, None


def choose_split(rows):
    games = sorted({r['gameId'] for r in rows})
    cnt = {g: sum(1 for r in rows if r['gameId'] == g) for g in games}
    total = len(rows)
    best = None
    for test in games:
        rest = [g for g in games if g != test]
        for i in range(len(rest)):
            for j in range(i + 1, len(rest)):
                val = [rest[i], rest[j]]
                train = [g for g in rest if g not in val]
                ns = [sum(cnt[g] for g in p) for p in (train, val, [test])]
                dev = sum(abs(n / total - t) for n, t in zip(ns, (0.7, 0.2, 0.1)))
                if best is None or dev < best[0]:
                    best = (dev, train, val, [test], ns)
    _, train, val, test, ns = best
    return dict(train=sorted(train), val=sorted(val), test=sorted(test),
                sizes=dict(train=ns[0], val=ns[1], test=ns[2]),
                ratios=[round(n / total, 4) for n in ns])


def zone_fg(rows, split, prior):
    """Cross-fitted player-zone FG; no current-game or future-split leakage."""
    out = []
    for r in rows:
        if r['gameId'] in split['test']:
            allowed = set(split['train'] + split['val'])
        elif r['gameId'] in split['val']:
            allowed = set(split['train'])
        else:
            allowed = set(split['train']) - {r['gameId']}
        h = [x for x in rows if x is not r and x['gameId'] in allowed
             and x['shooterId'] == r['shooterId'] and x['zoneGroup'] == r['zoneGroup']]
        makes = sum(x['outcome'] for x in h)
        att = len(h)
        p0 = prior.get(r['zoneGroup'], prior.get('overall', 0.45))
        out.append((makes + 8.0 * p0) / (att + 8.0))
    return out


def add_features(rows):
    for r in rows:
        f = {k: 0.0 for k in FEATURES36}
        for k in FEATURES36:
            if k.startswith('region__'):
                f[k] = 1.0 if REGIONS.get(r['region']) == k else 0.0
            elif k in r:
                f[k] = float(r[k])
        f['player_season_zone_fg'] = float(r['player_season_zone_fg'])
        r['features36'] = f
        r['features_main'] = dict(f, shotQuality=r['shotQuality'])
        r['features'] = r['features_main']


def matrix(rows, names):
    return np.array([[float(r['features'][k]) for k in names] for r in rows], float)


def fit_logit(X, y, l2):
    n, p = X.shape
    Xb = np.column_stack([np.ones(n), X])
    beta = np.zeros(p + 1)
    for _ in range(60):
        eta = Xb @ beta
        pr = sigmoid(eta)
        w = np.maximum(pr * (1 - pr), 1e-6)
        grad = Xb.T @ (y - pr)
        grad[1:] -= l2 * beta[1:]
        H = Xb.T @ (Xb * w[:, None])
        H[1:, 1:] += l2 * np.eye(p)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def fit_frac(X, y, l2):
    n, p = X.shape
    Xb = np.column_stack([np.ones(n), X])
    beta = np.zeros(p + 1)
    y = np.clip(y, 0.01, 0.99)
    for _ in range(60):
        eta = Xb @ beta
        pr = sigmoid(eta)
        w = np.maximum(pr * (1 - pr), 1e-6)
        z = eta + (y - pr) / w
        grad = Xb.T @ (y - pr)
        grad[1:] -= l2 * beta[1:]
        H = Xb.T @ (Xb * w[:, None])
        H[1:, 1:] += l2 * np.eye(p)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def pred(X, beta):
    return sigmoid(np.column_stack([np.ones(len(X)), X]) @ beta)


def auc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    order = np.argsort(s)
    y = y[order]
    pos = y.sum(); neg = len(y) - pos
    if pos == 0 or neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def metrics_make(y, p):
    y = np.asarray(y); p = np.clip(p, 1e-8, 1 - 1e-8)
    return dict(n=len(y), auc=round(auc(y, p), 4),
                brier=round(float(np.mean((p - y) ** 2)), 4),
                logloss=round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4),
                accuracy=round(float(np.mean((p >= .5) == y)), 4),
                mean_pred=round(float(p.mean()), 4), mean_y=round(float(y.mean()), 4))


def metrics_quality(y, p):
    y = np.asarray(y); p = np.clip(p, 0, 1)
    ss = np.sum((y - y.mean()) ** 2)
    return dict(n=len(y), mae=round(float(np.mean(np.abs(y - p))), 4),
                rmse=round(float(np.sqrt(np.mean((y - p) ** 2))), 4),
                r2=round(float(1 - np.sum((y - p) ** 2) / ss), 4) if ss else 0.0,
                corr=round(float(np.corrcoef(y, p)[0, 1]), 4))


def tune_logit(Xtr, ytr, Xv, yv):
    best = None
    for l2 in (0.01, 0.1, 1.0, 10.0, 100.0):
        b = fit_logit(Xtr, ytr, l2)
        m = metrics_make(yv, pred(Xv, b))
        if best is None or m['logloss'] < best[0]:
            best = (m['logloss'], l2, b, m)
    return best


def tune_frac(Xtr, ytr, Xv, yv):
    best = None
    for l2 in (0.01, 0.1, 1.0, 10.0, 100.0):
        b = fit_frac(Xtr, ytr, l2)
        m = metrics_quality(yv, pred(Xv, b))
        score = m['mae']
        if best is None or score < best[0]:
            best = (score, l2, b, m)
    return best


def main():
    raw = json.load(open(SNAP, encoding='utf-8'))['shots']
    rows, drops = [], {}
    for rec in raw:
        r, why = extract(rec)
        if r is None:
            drops[why] = drops.get(why, 0) + 1
        else:
            rows.append(r)
    print('on-ball rows', len(rows), 'drops', drops)
    split = choose_split(rows)
    print('split', split)
    prior = csv_prior()
    print('csv prior', prior)
    fgs = zone_fg(rows, split, prior)
    for r, v in zip(rows, fgs):
        r['player_season_zone_fg'] = v
    add_features(rows)

    tr = [r for r in rows if r['gameId'] in split['train']]
    va = [r for r in rows if r['gameId'] in split['val']]
    te = [r for r in rows if r['gameId'] in split['test']]

    out = {}
    # main: outcome, table 36 + shotQuality
    names_m = MAIN_FEATURES
    Xtr = matrix(tr, names_m); Xv = matrix(va, names_m); Xte = matrix(te, names_m)
    ytr = np.array([r['outcome'] for r in tr]); yv = np.array([r['outcome'] for r in va]); yte = np.array([r['outcome'] for r in te])
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-9] = 1
    Xtrn, Xvn, Xten = (Xtr - mu) / sd, (Xv - mu) / sd, (Xte - mu) / sd
    score, l2, beta, vm = tune_logit(Xtrn, ytr, Xvn, yv)
    print('make_logit val', vm, 'l2', l2)
    # refit train+val
    Xall = np.vstack([Xtrn, Xvn]); yall = np.concatenate([ytr, yv])
    beta_final = fit_logit(Xall, yall, l2)
    out['make_logit'] = dict(
        task='on_ball_make_logit', target='outcome', features=names_m,
        scaler=dict(mean=[float(x) for x in mu], scale=[float(x) for x in sd]),
        coef=[float(x) for x in beta_final[1:]], intercept=float(beta_final[0]), l2=l2,
        metrics=dict(train=metrics_make(ytr, pred(Xtrn, beta_final)),
                     val=metrics_make(yv, pred(Xvn, beta_final)),
                     test=metrics_make(yte, pred(Xten, beta_final))),
        note='shotQuality used as a feature; quality = P(made) × 100',
    )
    # no-sq ablation
    names_ns = FEATURES36
    Xtr2 = matrix(tr, names_ns); Xv2 = matrix(va, names_ns); Xte2 = matrix(te, names_ns)
    mu2, sd2 = Xtr2.mean(0), Xtr2.std(0); sd2[sd2 < 1e-9] = 1
    Xtr2n, Xv2n, Xte2n = (Xtr2 - mu2) / sd2, (Xv2 - mu2) / sd2, (Xte2 - mu2) / sd2
    _, l2n, _, vmn = tune_logit(Xtr2n, ytr, Xv2n, yv)
    bn = fit_logit(np.vstack([Xtr2n, Xv2n]), np.concatenate([ytr, yv]), l2n)
    out['make_logit_nosq'] = dict(
        task='on_ball_make_logit_nosq', target='outcome', features=names_ns,
        scaler=dict(mean=[float(x) for x in mu2], scale=[float(x) for x in sd2]),
        coef=[float(x) for x in bn[1:]], intercept=float(bn[0]), l2=l2n,
        metrics=dict(train=metrics_make(ytr, pred(Xtr2n, bn)),
                     val=metrics_make(yv, pred(Xv2n, bn)),
                     test=metrics_make(yte, pred(Xte2n, bn))),
        note='Control without shotQuality; quality = P(made) × 100',
    )
    # quality fractional logit
    qtr = np.array([r['shotQuality'] / 100 for r in tr]); qv = np.array([r['shotQuality'] / 100 for r in va]); qte = np.array([r['shotQuality'] / 100 for r in te])
    _, l2q, _, vmq = tune_frac(Xtr2n, qtr, Xv2n, qv)
    bq = fit_frac(np.vstack([Xtr2n, Xv2n]), np.concatenate([qtr, qv]), l2q)
    out['quality_logit'] = dict(
        task='on_ball_quality_logit', target='shotQuality/100', features=names_ns,
        scaler=dict(mean=[float(x) for x in mu2], scale=[float(x) for x in sd2]),
        coef=[float(x) for x in bq[1:]], intercept=float(bq[0]), l2=l2q,
        metrics=dict(train=metrics_quality(qtr, pred(Xtr2n, bq)),
                     val=metrics_quality(qv, pred(Xv2n, bq)),
                     test=metrics_quality(qte, pred(Xte2n, bq))),
        note='Fractional logit on continuous shotQuality; quality = sigmoid(Xβ) × 100',
    )
    print('no-sq val', vmn)
    print('quality val', vmq)
    print('make test', out['make_logit']['metrics']['test'])
    print('no-sq test', out['make_logit_nosq']['metrics']['test'])
    print('quality test', out['quality_logit']['metrics']['test'])

    payload = dict(
        schemaVersion=1, generatedAt='2026-11-18', source='two JSON snapshots + ACB zone CSV',
        scope='on-ball only; catch-and-shoot excluded; fouled shots excluded',
        split=split, csvPrior=prior, drops=drops,
        features36=FEATURES36, mainFeatures=MAIN_FEATURES,
        models=out,
    )
    json.dump(payload, open(os.path.join(ROOT, 'models', 'onball_lr.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, separators=(',', ':'))
    outdir = os.path.join(ROOT, 'splits_lr'); os.makedirs(outdir, exist_ok=True)
    for part, arr in (('train', tr), ('val', va), ('test', te)):
        obj = dict(schemaVersion=1, split=part, target=dict(make='outcome', quality='shotQuality'),
                   games=split[part], counts=dict(n=len(arr), made=int(sum(r['outcome'] for r in arr)),
                                                  fouled_excluded=0),
                   featureNames=dict(make=MAIN_FEATURES, quality=FEATURES36),
                   records=[dict(shotId=r['shotId'], gameId=r['gameId'], shooterId=r['shooterId'],
                                 period=r['period'], outcome=r['outcome'], shotQuality=r['shotQuality'],
                                 features=r['features_main'], featuresQuality=r['features36'],
                                 split=part) for r in arr])
        p = os.path.join(outdir, f'{part}.json')
        json.dump(obj, open(p, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
        print('split', p, os.path.getsize(p) // 1024, 'KB')
    manifest = dict(schemaVersion=1, generatedAt='2026-11-18', split=split,
                    scope='on-ball; catch-and-shoot and fouled excluded',
                    counts={p: sum(1 for r in rows if r['gameId'] in split[p]) for p in ('train', 'val', 'test')},
                    features=dict(make=MAIN_FEATURES, quality=FEATURES36),
                    csvPrior=prior, drops=drops,
                    note='No synthetic rows; only provided JSON/CSV.')
    json.dump(manifest, open(os.path.join(outdir, 'manifest.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('manifest written')


if __name__ == '__main__':
    main()
