# -*- coding: utf-8 -*-
"""
FB off-ball shot quality · per-frame deployment v2 (event-driven, equivalent to the "1-metre rule")
========================================================
Semantics: score every offensive player who is not holding the ball for each minimal time unit = 1 frame (40ms), assuming they catch and shoot immediately.
  Ball-in-hand state: the frame falls inside some player's touch interval (vendor event) -> computed live
  Pass state: the frame falls inside a pass event interval (ball in the air) -> everyone's qSQ is frozen to the value of the last frame before the pass
              (pass.startFrame-1, i.e. the "moment-of-pass" snapshot used at training time)
  Catch: after the pass ends, the receiver's touch begins -> live computation resumes
  (The original "1-metre rule" was replaced by vendor-event detection: in this dataset the ball
   coordinates are systematically offset from player centre points — on the 40ms-before-pass
   snapshot frames the ball is more than 1m from the player 90% of the time, while the event
   timeline matches the snapshot frames 99.7% of the time)
  All other frames (shot flight/loose ball/dead ball) produce no output
"""
import gzip, json, glob, csv, math, os
from bisect import bisect_right
import numpy as np

BASE = os.environ.get('FBQSQ_DATA', 'data')
MATCHES = os.path.join(BASE, "matches")
OUT = os.path.join(BASE, 'out')
OUTD = OUT + "/未持球人逐帧"
os.makedirs(OUTD, exist_ok=True)
CSV_PATH = OUT + "/fb特征_传球时刻_已填充.csv"
RIM_X = 40.5

# ---------- 1. Rosters / season FG% ----------
src = open(OUT + "/FB_qSQ_build.py").read()
head = src.split("# ================= 2. Extract 'moment-of-pass' features")[0]
g = {}
exec(head, g)
get_season_zone_fg = g["get_season_zone_fg"]
roster, game_dates = {}, {}
for f in glob.glob(MATCHES + "/*/*_game_data.json"):
    d = json.load(open(f))
    game_dates[d["gameId"]] = d["date"][:10]
    for side in ["homeTeam", "awayTeam"]:
        for p in d[side]["players"]:
            roster[p["playerId"]] = (p["firstName"], p["lastName"], d[side]["teamName"], d[side]["teamId"])

# ---------- 2. Zone geometry classifier ----------
def classify(x, y, rim_x):
    dx = x - rim_x; dy = y
    dist = math.hypot(dx, dy)
    if (x >= 0) != (rim_x >= 0):
        return "backcourt"
    if dist > 30:
        return "far"
    if dist <= 4.5:
        return "ra"
    if abs(dy) <= 8.1 and dist <= 15.2:
        return "key"
    phi = math.degrees(math.atan2(abs(dy), abs(dx)))
    side = "left" if (dy > 0) == (rim_x < 0) else "right"   # attacking -40.5 basket: left=y>0; attacking +40.5 basket: left=y<0
    if dist < 22.0:
        if phi > 78.5 and abs(dy) > 21.7:
            return f"{side} corner three"
        if phi <= 23: return "middle two"
        if phi <= 79: return f"{side} wing two"
        return f"{side} corner two"
    if phi <= 23: return "middle three"
    if phi <= 78.5: return f"{side} wing three"
    return f"{side} corner three"

REGIONS = ["ra", "key", "middle two", "left corner two", "left wing two", "right corner two",
           "right wing two", "left corner three", "right corner three", "left wing three",
           "right wing three", "middle three", "backcourt", "far"]

# ---------- 3. Deployment model (28 features, first 8 games for training, C=10) ----------
rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8-sig")))
mdl = [r for r in rows if r["status"] == "matched" and r["fouled"] == "0" and r["blocked"] == "0"
       and r["qSQ"] != "" and r["has_tracking"] == "1" and r["player_season_zone_fg"] != ""
       and r["contestLevel_ordinal"] != "" and r["passer_pos_x"] != "" and r["distance_shot"] != ""
       and r["shotClock"] != "" and r["region"] in REGIONS]
q = np.array([float(r["qSQ"]) for r in mdl]) / 100.0
y = np.array([int(float(r["outcome"])) for r in mdl])
gids = np.array([int(r["gameId"]) for r in mdl])
sg = sorted(set(gids.tolist()), key=lambda x: game_dates[x])
train_games = sg[:8]
FEATS = ["player_season_zone_fg", "distance", "n_def_5ft", "n_def_3ft", "n_def_10ft", "shooter_speed",
         "nearest_def_dist_tracking", "nearest_def_speed", "shotClock", "def_in_restricted_4ft",
         "def_in_paint_8ft", "passer_pos_x", "passer_pos_y", "createdFromPaint"] + [f"region__{r}" for r in REGIONS]
X = np.column_stack([[float(r[f]) for r in mdl] for f in FEATS])
trm = np.isin(gids, train_games)
mu = X[trm].mean(0); sd = X[trm].std(0); sd[sd < 1e-9] = 1
Xtr = (X[trm] - mu) / sd

def sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def fit(Xm, yv, lam):
    n, p = Xm.shape; w = np.zeros(p)
    for _ in range(60):
        ph = sig(Xm @ w); W = np.maximum(ph * (1 - ph), 1e-8)
        gg = Xm.T @ (ph - yv) / n + 2 * lam * w
        H = Xm.T @ (Xm * W[:, None]) / n + 2 * lam * np.eye(p)
        try: dw = np.linalg.solve(H, gg)
        except np.linalg.LinAlgError: dw = np.linalg.lstsq(H, gg, rcond=None)[0]
        w -= dw
        if np.max(np.abs(dw)) < 1e-9: break
    return w
w = fit(Xtr, y[trm], 0.5 / 10.0)
a_, b_ = np.polyfit(sig(Xtr @ w), q[trm], 1)
print(f"Deployment model: 28 features C=10 trained on {int(trm.sum())} shots, calibration a={a_:.3f} b={b_:.3f}")

fg_cache = {}
def season_fg(pid, region):
    k = (pid, region)
    if k not in fg_cache:
        fg_cache[k] = get_season_zone_fg(pid, region)
    return fg_cache[k]

HEADER = ["gameId", "frameIdx", "wallClock", "period", "gameClock", "shotClock", "state",
          "teamId", "playerId", "player_name", "x", "y", "region",
          "season_zone_fg", "distance", "n_def_5ft", "nearest_def_dist", "quality_0_100"]

def score_one(px, py, spd, pid, hx, hy, defs, sc, rim_x):
    dist = math.hypot(px - rim_x, py)
    region = classify(px, py, rim_x)
    fg = season_fg(pid, region)
    ds = sorted((math.hypot(dx - px, dy - py), sp) for dx, dy, sp in defs)
    vec = np.array([fg, dist,
                    sum(1 for d, _ in ds if d <= 5), sum(1 for d, _ in ds if d <= 3), sum(1 for d, _ in ds if d <= 10),
                    spd, ds[0][0], ds[0][1], sc,
                    sum(1 for dx, dy, _ in defs if math.hypot(dx - rim_x, dy) <= 4),
                    sum(1 for dx, dy, _ in defs if math.hypot(dx - rim_x, dy) <= 8),
                    hx, hy, 0.0] + [1.0 if region == r else 0.0 for r in REGIONS])
    qual = float(np.clip(a_ * sig(((vec - mu) / sd) @ w) + b_, 0, 1)) * 100
    return region, fg, dist, ds[0][0], qual

# ---------- 4. Per-frame deployment (event-driven state machine) ----------
games = sorted(glob.glob(MATCHES + "/*/*_tracking_data.jsonl.gz"), key=lambda p: int(p.split("/")[-2]))
tot_frames = tot_rows = 0
for path in games:
    game_id = int(path.split("/")[-2])
    ev = json.load(open(f"{MATCHES}/{game_id}/{game_id}_dynamic_events.json"))
    touches = sorted([t for t in ev["touches"] if t.get("startFrame") is not None and t.get("endFrame") is not None],
                     key=lambda t: t["startFrame"])
    passes = sorted([p for p in ev["passes"] if p.get("startFrame") is not None and p.get("endFrame") is not None],
                    key=lambda p: p["startFrame"])
    t_starts = [t["startFrame"] for t in touches]
    p_starts = [p["startFrame"] for p in passes]

    def touch_at(f):
        i = bisect_right(t_starts, f) - 1
        if i >= 0 and touches[i]["endFrame"] > f:
            return touches[i]
        return None

    def pass_at(f):
        i = bisect_right(p_starts, f) - 1
        if i >= 0 and passes[i]["endFrame"] > f:
            return passes[i]
        return None

    out_path = f"{OUTD}/{game_id}_offball_frames.csv"
    fo = open(out_path, "w", newline="", encoding="utf-8-sig")
    wcsv = csv.writer(fo)
    wcsv.writerow(HEADER)
    frozen = None
    nf = nr = nfrz = 0
    with gzip.open(path) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("gameClockStopped"):
                continue
            sc = d.get("shotClock")
            if sc is None:
                continue
            f = d["frameIdx"]
            tp = touch_at(f)
            if tp is None:
                if pass_at(f) is not None and frozen is not None:
                    for r in frozen[1]:
                        wcsv.writerow(r[:6] + ["pass_frozen"] + r[7:])
                        nr += 1; nfrz += len(frozen[1])
                continue
            # ---- Ball in hand: live computation ----
            hid = tp["playerId"]
            det_home = [p for p in d["homePlayers"] if p.get("isDetected") == 1]
            det_away = [p for p in d["awayPlayers"] if p.get("isDetected") == 1]
            if len(det_home) + len(det_away) < 8:
                continue
            holder = next((p for p in det_home + det_away if p["playerId"] == hid), None)
            if holder is None:
                continue
            side = "home" if any(p["playerId"] == hid for p in det_home) else "away"
            offense = [p for p in (det_home if side == "home" else det_away) if p["playerId"] != hid]
            defs = [(p["xyz"][0], p["xyz"][1], p.get("speed", 0.0) or 0.0)
                    for p in (det_away if side == "home" else det_home)]
            if not defs or not offense:
                continue
            team_id = roster.get(hid, ("", "", "", None))[3]
            hx, hy = holder["xyz"][0], holder["xyz"][1]
            new_rows = []
            for p in offense:
                px, py = p["xyz"][0], p["xyz"][1]
                rim_x = RIM_X if px >= 0 else -RIM_X
                region, fg, dist, ndd, qual = score_one(px, py, p.get("speed", 0.0) or 0.0,
                                                        p["playerId"], hx, hy, defs, sc, rim_x)
                nm = roster.get(p["playerId"])
                row = [game_id, f, d["wallClock"], d["period"], round(d["gameClock"], 2),
                       round(sc, 2), "ball_in_hand", team_id, p["playerId"],
                       f"{nm[0]} {nm[1]}" if nm else "", round(px, 2), round(py, 2), region,
                       round(fg, 3) if fg is not None else "", round(dist, 2),
                       int(sum(1 for dx, dy, _ in defs if math.hypot(dx - px, dy - py) <= 5)),
                       round(ndd, 2), round(qual, 1)]
                new_rows.append(row)
                wcsv.writerow(row)
                nr += 1
            frozen = (team_id, new_rows)   # frozen snapshot of the last frame before the pass
            nf += 1
    fo.close()
    tot_frames += nf; tot_rows += nr
    print(f"game {game_id}: live frames {nf} / live rows {nr} / frozen rows {nfrz} -> {os.path.basename(out_path)}")
print(f"\nTotal: live frames {tot_frames}, live rows {tot_rows}, output dir {OUTD}")
