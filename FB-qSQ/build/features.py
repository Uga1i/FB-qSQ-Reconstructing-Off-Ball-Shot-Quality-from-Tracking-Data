"""Shared geometry + feature engineering for the shot-quality project.

All coordinates are normalised so the attacked basket is at (-40.75, 0), the
baseline is x = -47, sidelines are y = +/-25.  Input tracking coordinates are
rotated by 180 degrees when necessary (the source data rotates whole
possessions, so shot.location and tracking only agree up to that transform).
"""
import math
import numpy as np

HOOP = (-40.75, 0.0)
COURT_HALF_L = 47.0
COURT_HALF_W = 25.0

ON_FEATURES = [
    'dist', 'angle', 'is_three', 'is_corner3', 'is_paint', 'is_ra', 'is_mid',
    'is_heave', 'speed', 'def_dist', 'def_along', 'def_lat', 'def_between',
    'def_speed', 'def_hoop_dist', 'n_def_4', 'n_def_6', 'n_def_10', 'help_dist',
    'shot_clock', 'dribbles', 'release_time', 'mate_nearest', 'team_paint',
    'type_jumper', 'type_layup', 'type_post', 'type_floater',
]
OFF_FEATURES = [
    'dist', 'angle', 'is_three', 'is_corner3', 'is_paint', 'is_ra', 'is_mid',
    'is_heave', 'speed', 'def_dist', 'def_along', 'def_lat', 'def_between',
    'def_speed', 'def_hoop_dist', 'n_def_4', 'n_def_6', 'n_def_10', 'help_dist',
    'shot_clock', 'pass_dist', 'passer_hoop', 'pass_angle', 'lane_open',
    'passer_def_dist', 'mate_nearest', 'team_paint', 'ball_speed',
]


def rot180(x, y):
    return -x, -y


def choose_transform(shooter_xy, target_xy):
    """Return (sx, sy) = +1 identity or -1 180deg rotation that puts the
    shooter closest to target_xy (the recorded shot location)."""
    x, y = shooter_xy
    d0 = (x - target_xy[0]) ** 2 + (y - target_xy[1]) ** 2
    d1 = (-x - target_xy[0]) ** 2 + (-y - target_xy[1]) ** 2
    return 1 if d0 <= d1 else -1


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def player_geometry(cur, opponents, hoop=HOOP):
    """Features that are available for any player at any frame."""
    px, py = cur['xyz'][0], cur['xyz'][1]
    dx, dy = px - hoop[0], py - hoop[1]
    dist = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(abs(dy), abs(dx)))
    vx, vy = hoop[0] - px, hoop[1] - py
    L = math.hypot(vx, vy) or 1e-6
    ux, uy = vx / L, vy / L
    ds = []
    for q in opponents:
        qx, qy = q['xyz'][0], q['xyz'][1]
        d = math.hypot(px - qx, py - qy)
        relx, rely = qx - px, qy - py
        along = relx * ux + rely * uy
        lateral = abs(relx * uy - rely * ux)
        between = 1.0 if (0.0 < along < L + 1.5 and lateral < 3.0) else 0.0
        ds.append((d, along, lateral, between, q))
    ds.sort(key=lambda z: z[0])
    if ds:
        d0, along0, lat0, between0, q0 = ds[0]
        def_hoop = math.hypot(q0['xyz'][0] - hoop[0], q0['xyz'][1] - hoop[1])
        def_speed = q0.get('speed', 0) or 0.0
    else:
        d0, along0, lat0, between0, q0 = 40.0, 40.0, 40.0, 0.0, None
        def_hoop, def_speed = 40.0, 0.0
    team_paint = sum(1 for q in opponents if q['xyz'][0] < hoop[0] + 19.0 and abs(q['xyz'][1]) < 8.0)
    return dict(
        dist=dist, angle=angle, speed=float(cur.get('speed') or 0.0),
        def_dist=d0, def_along=max(0.0, min(along0, 40.0)), def_lat=min(lat0, 40.0),
        def_between=between0, def_speed=def_speed, def_hoop_dist=def_hoop,
        n_def_4=float(sum(1 for z in ds if z[0] <= 4.0)),
        n_def_6=float(sum(1 for z in ds if z[0] <= 6.0)),
        n_def_10=float(sum(1 for z in ds if z[0] <= 10.0)),
        help_dist=min((z[0] for z in ds[1:]), default=40.0),
        team_paint=float(team_paint),
    )


def zone_features(dist, y, three):
    return dict(
        is_three=1.0 if three else 0.0,
        is_corner3=1.0 if (three and abs(y) >= 21.5) else 0.0,
        is_paint=1.0 if (abs(y) <= 8.0 and dist < 19.0) else 0.0,
        is_ra=1.0 if dist <= 4.0 else 0.0,
        is_mid=1.0 if (not three and 4.0 < dist < 22.0) else 0.0,
        is_heave=1.0 if dist >= 35.0 else 0.0,
    )


def build_frame(rec, offense_key='shooterId', transform=None):
    """Normalise one snapshot's players.

    Returns (players_norm, opponents_norm, ball_norm, shooter_norm, team_key).
    """
    t = rec.get('tracking') or {}
    home = [dict(p) for p in (t.get('homePlayers') or [])]
    away = [dict(p) for p in (t.get('awayPlayers') or [])]
    pid = rec['shot'][offense_key]
    side = None
    for s, arr in (('home', home), ('away', away)):
        if any(p['playerId'] == pid for p in arr):
            side = s
    if side is None:
        return None
    if transform is None:
        target = rec['shot'].get('location')
        if target is None:
            return None
        p = next(p for p in (home + away) if p['playerId'] == pid)
        transform = choose_transform((p['xyz'][0], p['xyz'][1]), target)
    allp = home + away
    for p in allp:
        p['xyz'] = [transform * p['xyz'][0], transform * p['xyz'][1], p['xyz'][2]]
    ball = t.get('ball')
    if ball and ball.get('xyz'):
        ball = dict(ball)
        ball['xyz'] = [transform * ball['xyz'][0], transform * ball['xyz'][1], ball['xyz'][2]]
    else:
        ball = None
    team = home if side == 'home' else away
    opp = away if side == 'home' else home
    shooter = next(p for p in team if p['playerId'] == pid)
    return team, opp, ball, shooter, side, transform


def nearest_teammate(cur, team):
    d = [math.hypot(cur['xyz'][0] - p['xyz'][0], cur['xyz'][1] - p['xyz'][1])
         for p in team if p['playerId'] != cur['playerId']]
    return min(d, default=0.0)


def point_to_segment(p, a, b):
    ax, ay = a
    bx, by = b
    px, py = p
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))
