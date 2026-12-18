import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BUILD)
from onball_lr import fit_logit, pred, auc


def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p); e = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (p >= lo) & (p < hi if b < bins - 1 else p <= hi)
        if m.sum(): e += abs(y[m].mean() - p[m].mean()) * m.sum() / len(y)
    return float(e)


def metrics(y, p):
    y = np.asarray(y); p = np.clip(p, 1e-8, 1 - 1e-8)
    return dict(n=len(y), auc=round(float(auc(y, p)), 4),
                brier=round(float(np.mean((p - y) ** 2)), 4),
                logloss=round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 4),
                accuracy=round(float(np.mean((p >= .5) == y)), 4),
                ece=round(ece(y, p), 4), mean_pred=round(float(p.mean()), 4),
                mean_y=round(float(y.mean()), 4))


rows = []
for p in ('train', 'val', 'test'):
    for r in json.load(open(os.path.join(ROOT, 'splits_a_nosq', f'{p}.json'), encoding='utf-8'))['records']:
        r['split'] = p
        rows.append(r)
names = list(rows[0]['features'].keys())
print('features', len(names), 'has shotQuality', 'shotQuality' in names,
      'has player_fg', 'player_season_zone_fg' in names)
X = np.array([[r['features'][k] for k in names] for r in rows], float)
y = np.array([r['outcome'] for r in rows], float)
tr = [i for i, r in enumerate(rows) if r['split'] == 'train']
va = [i for i, r in enumerate(rows) if r['split'] == 'val']
te = [i for i, r in enumerate(rows) if r['split'] == 'test']
mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-9] = 1
best = None
for l2 in (0.1, 1.0, 10.0, 100.0):
    b = fit_logit((X[tr] - mu) / sd, y[tr], l2)
    m = metrics(y[va], pred((X[va] - mu) / sd, b))
    if best is None or m['logloss'] < best[0]:
        best = (m['logloss'], l2, m)
l2 = best[1]
b_final = fit_logit(np.vstack([(X[tr] - mu) / sd, (X[va] - mu) / sd]),
                    np.concatenate([y[tr], y[va]]), l2)
p_test = pred((X[te] - mu) / sd, b_final)
games = sorted({r['gameId'] for r in rows})
p_oof = np.zeros(len(rows))
for fi in range(5):
    tg = set(games[fi * 2:fi * 2 + 2])
    rest = [g for g in games if g not in tg]
    val = rest[fi % len(rest)]
    ti = [i for i, r in enumerate(rows) if r['gameId'] not in tg and r['gameId'] != val]
    si = [i for i, r in enumerate(rows) if r['gameId'] in tg]
    m2, s2 = X[ti].mean(0), X[ti].std(0); s2[s2 < 1e-9] = 1
    bb = fit_logit((X[ti] - m2) / s2, y[ti], l2)
    p_oof[si] = pred((X[si] - m2) / s2, bb)
out = dict(task='on_ball_make_logit_a_nosq', target='outcome', features=names,
           scaler=dict(mean=[float(x) for x in mu], scale=[float(x) for x in sd]),
           coef=[float(x) for x in b_final[1:]], intercept=float(b_final[0]), l2=l2,
           metrics=dict(val=best[2], test=metrics(y[te], p_test), oof=metrics(y, p_oof)),
           note='Version A drops shotQuality; keeps player_season_zone_fg; no shotQuality feature/label')
json.dump(out, open(os.path.join(ROOT, 'models', 'onball_lr_a_nosq.json'), 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
print('l2', l2, 'val', best[2], 'test', out['metrics']['test'], 'oof', out['metrics']['oof'])
