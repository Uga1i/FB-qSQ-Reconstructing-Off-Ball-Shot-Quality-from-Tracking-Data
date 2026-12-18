# -*- coding: utf-8 -*-
"""Show one full possession: possession-114086-1-15 (12624-13619, free throws -> continuous passes -> catch-and-shoot three made)
   1) Generate the reference-page demo: assets/demo_114086.bin (whole possession) + HTML injection of the dual-model overlay
   2) Generate per-frame data for the key offensive segment (13435-13619) for mp4 rendering"""
import json, gzip, struct, os, re, math
from collections import defaultdict
import openpyxl
import numpy as np

DATA_DIR = os.environ.get("FBQSQ_DATA", "data")
OUT = os.path.join(DATA_DIR, "viz_out")
FB = os.path.join(DATA_DIR, "out")
REF = os.path.join(DATA_DIR, "shot_quality_court_3d.html")
TRACK = os.path.join(DATA_DIR, "114086_tracking_data.jsonl.gz")
EV = os.path.join(DATA_DIR, "114086_dynamic_events.json")
XLSX = os.path.join(DATA_DIR, "114086_两次命中片段_持球人投篮质量.xlsx")
F_START, F_END = 12624, 13619
KEY_START = 13435

# ---- Reuse the FB model (exec the deployment script header) ----
src = open(FB + "/deploy_offball_frames.py").read()
head = src.split("# ---------- 4. Per-frame deployment")[0]
g = {}
exec(head, g)
score_one = g["score_one"]; roster = g["roster"]; RIM_X = g["RIM_X"]; season_fg = g["season_fg"]; REGIONS = g["REGIONS"]

# ---- Events: touch intervals of this possession ----
ev = json.load(open(EV))
touches = sorted([t for t in ev["touches"] if t.get("possessionId") == "possession-114086-1-15"
                  and t.get("startFrame") is not None and t.get("endFrame") is not None],
                 key=lambda t: t["startFrame"])
t_starts = [t["startFrame"] for t in touches]
def touch_at(f):
    i = __import__("bisect").bisect_right(t_starts, f) - 1
    if i >= 0 and touches[i]["endFrame"] > f:
        return touches[i]
    return None

# Dribble events (improves dribblesBefore for the holder on-ball model)
drib_by_touch = {}
for dr in ev.get("dribbles", []):
    if dr.get("touchId") and dr.get("frame") is not None:
        drib_by_touch.setdefault(dr["touchId"], []).append(int(dr["frame"]))

# ---- xlsx ball-handler quality (13435-13585) ----
wb = openpyxl.load_workbook(XLSX, data_only=True)
ws = wb["持球人投篮质量"]
onball = {}
for r in ws.iter_rows(min_row=2, values_only=True):
    if r[0] == "shot-114086-1-17":
        onball[int(r[2])] = dict(pid=int(r[5]), jersey=str(r[4]), q=float(r[17]),
                                 shooter=(r[6] == "是"), sc=float(r[14]))

# ---- Tracking frames ----
need = set(range(F_START, F_END + 1))
track = {}
with gzip.open(TRACK) as fh:
    for line in fh:
        d = json.loads(line)
        if d["frameIdx"] in need:
            track[d["frameIdx"]] = d
            if len(track) == len(need):
                break
assert len(track) == len(need), f"Tracking coverage {len(track)}/{len(need)}"

# ---- On-ball model (onball_lr_a_nosq): ball handler 36 features computed online ----
OBM = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "onball_lr_a_nosq.json")))
OB_FEATS = OBM["features"]
OB_COEF = np.array(OBM["coef"], dtype=float)
OB_MU = np.array(OBM["scaler"]["mean"], dtype=float)
OB_SD = np.array(OBM["scaler"]["scale"], dtype=float)
OB_B = float(OBM["intercept"])
ATT_RIM = -40.75   # attacking basket for this possession (all shots in this possession are on the negative-x side)

def region_app(x, y):
    """Python port of the reference page regionOf (canonical: attacking basket at -40.75)."""
    dx = x - ATT_RIM
    dist = math.hypot(dx, y)
    if dx > 40.75:
        return "backcourt"
    if dist >= 35:
        return "far"
    three = dist >= 23.75 or abs(y) >= 22.0
    spread = math.degrees(math.atan2(abs(y), max(abs(dx), 0.01)))
    side = "left" if y >= 0 else "right"
    if three:
        if abs(y) >= 22.0:
            return f"{side} corner three"
        if spread <= 30:
            return "middle three"
        return f"{side} wing three"
    if dist <= 4.0:
        return "ra"
    if abs(y) <= 8.0 and dx <= 19:
        return "key"
    if abs(y) >= 13 and spread >= 55:
        return f"{side} corner two"
    if spread <= 35:
        return "middle two"
    return f"{side} wing two"

def onball_q(d, holder, sc, drib=0.0):
    """Ball handler 36 features -> on-ball model quality (0-100)."""
    hx, hy = holder["xyz"][0], holder["xyz"][1]
    dist = math.hypot(hx - ATT_RIM, hy)
    region = region_app(hx, hy)
    fg = season_fg(holder["playerId"], region)
    det_home = [p for p in d["homePlayers"] if p.get("isDetected") == 1]
    det_away = [p for p in d["awayPlayers"] if p.get("isDetected") == 1]
    hside = "home" if any(p["playerId"] == holder["playerId"] for p in det_home) else "away"
    defs = [(p["xyz"][0], p["xyz"][1], p.get("speed", 0.0) or 0.0)
            for p in (det_away if hside == "home" else det_home)]
    dd = sorted((math.hypot(dx - hx, dy - hy), sp) for dx, dy, sp in defs)
    ndd, nds = dd[0]
    ord_ = 4 if ndd < 2 else (3 if ndd < 4 else (2 if ndd < 6 else (1 if ndd < 8 else 0)))
    bl = d.get("ball") or {}
    bz = bl["xyz"][2] if bl.get("xyz") else 8.0
    bs = bl.get("speed") or 0.0
    v = dict(player_season_zone_fg=fg,
             distance=dist,
             n_def_5ft=sum(1 for dx, dy, _ in defs if math.hypot(dx - hx, dy - hy) <= 5),
             n_def_3ft=sum(1 for dx, dy, _ in defs if math.hypot(dx - hx, dy - hy) <= 3),
             n_def_10ft=sum(1 for dx, dy, _ in defs if math.hypot(dx - hx, dy - hy) <= 10),
             nearest_def_dist_tracking=ndd, nearest_def_speed=nds,
             shooter_speed=holder.get("speed", 0.0) or 0.0,
             shotClock=sc, late_clock=1.0 if sc <= 4 else 0.0,
             dribblesBefore=float(drib), catchAndShoot=0.0, assistOpp=0.0, createdFromPaint=0.0,
             contested=1.0, contestLevel_ordinal=float(ord_),
             ball_z=bz, ball_speed=bs, period=float(d.get("period") or 1),
             def_in_restricted_4ft=sum(1 for dx, dy, _ in defs if math.hypot(dx - ATT_RIM, dy) <= 4),
             def_in_paint_8ft=sum(1 for dx, dy, _ in defs if math.hypot(dx - ATT_RIM, dy) <= 8))
    for r in REGIONS:
        v[f"region__{r}"] = 1.0 if region == r else 0.0
    v["three"] = 1.0 if "three" in region else 0.0
    x = np.array([v.get(k, 0.0) for k in OB_FEATS], dtype=float)
    z = OB_B + float(np.sum(OB_COEF * (x - OB_MU) / OB_SD))
    qq = 1.0 / (1.0 + math.exp(-z)) * 100.0
    # linear calibration to match the xlsx pipeline scale (fitted on the xlsx 126 frames: MAE 6.9->5.4)
    qq = 0.653 * qq + 7.0
    return float(min(100.0, max(0.0, qq))), region

# ---- Validation: compare against the xlsx ball handler for 13435-13585 ----
xlsx_pids = {r["pid"] for r in onball.values()}
diffs, hits = [], 0
for f in sorted(onball):
    d = track[f]
    hid = onball[f]["pid"]
    holder = next((p for p in d["homePlayers"] + d["awayPlayers"] if p["playerId"] == hid), None)
    if holder is None:
        continue
    tp2 = touch_at(f)
    dr2 = drib_by_touch.get(tp2["id"], []) if tp2 else []
    qq, reg = onball_q(d, holder, onball[f]["sc"], sum(1 for x in dr2 if x <= f))
    diffs.append(qq - onball[f]["q"])
    hits += 1
if diffs:
    print(f"On-ball model recomputed vs xlsx: n={hits}, MAE={np.mean(np.abs(diffs)):.2f} pts, mean bias={np.mean(diffs):+.2f}")

# ---- Per frame: FB quality for off-ball players + on-ball model quality for the holder ----
fbq = {}
vframes = []
for f in sorted(need):
    d = track[f]
    m = {}
    tp = touch_at(f)
    sc = d.get("shotClock")
    if f in onball:
        sc = onball[f]["sc"]
        m[onball[f]["pid"]] = onball[f]["q"]          # holder = on-ball model (xlsx window)
    elif tp is not None and sc is not None:
        holder = next((p for p in d["homePlayers"] + d["awayPlayers"]
                       if p["playerId"] == tp["playerId"] and p.get("isDetected") == 1), None)
        if holder is not None:
            dr = drib_by_touch.get(tp["id"], [])
            qq, reg = onball_q(d, holder, sc, sum(1 for x in dr if x <= f))  # remaining frames: on-ball model computed online
            m[tp["playerId"]] = qq
    if tp is not None and sc is not None:
        hid = tp["playerId"]
        det_home = [p for p in d["homePlayers"] if p.get("isDetected") == 1]
        det_away = [p for p in d["awayPlayers"] if p.get("isDetected") == 1]
        side = "home" if any(p["playerId"] == hid for p in det_home) else "away"
        off = [p for p in (det_home if side == "home" else det_away) if p["playerId"] != hid]
        defs = [(p["xyz"][0], p["xyz"][1], p.get("speed", 0.0) or 0.0)
                for p in (det_away if side == "home" else det_home)]
        holder = next((p for p in det_home + det_away if p["playerId"] == hid), None)
        if holder is not None and defs:
            hx, hy = holder["xyz"][0], holder["xyz"][1]
            for p in off:
                px, py = p["xyz"][0], p["xyz"][1]
                rim_x = RIM_X if px >= 0 else -RIM_X
                try:
                    region, fg, dist, ndd, qq = score_one(px, py, p.get("speed", 0.0) or 0.0,
                                                          p["playerId"], hx, hy, defs, sc, rim_x)
                except Exception:
                    continue
                m[p["playerId"]] = qq
    if m:
        fbq[f] = m
    # key-segment video frames (keep only frames where the holder exists and has an on-ball model value, i.e. the xlsx window 13435-13585)
    if f >= KEY_START and f in onball and m:
        nm = roster.get(onball[f]["pid"])
        handler = dict(pid=onball[f]["pid"], jersey=onball[f]["jersey"],
                       name=f"{nm[0]} {nm[1]}" if nm else "",
                       x=0, y=0, q=onball[f]["q"], shooter=onball[f]["shooter"])
        offb = []
        for pid, qq in m.items():
            if pid == handler["pid"]:
                continue
            p = next((x for x in det_home + det_away if x["playerId"] == pid), None)
            nm2 = roster.get(pid)
            offb.append(dict(pid=pid, jersey=str(p.get("jersey") or "") if p else "",
                             name=f"{nm2[0]} {nm2[1]}" if nm2 else "",
                             x=round(p["xyz"][0], 2), y=round(p["xyz"][1], 2), q=round(qq, 1)))
        b = d.get("ball") or {}
        vframes.append(dict(clip="possession-114086-1-15", kind="One possession · continuous passes into a catch-and-shoot three",
                            frame=f, clock=f"{int(d['gameClock']//60):02d}:{d['gameClock']%60:04.1f}",
                            shot_clock=round(sc, 1) if sc is not None else 0,
                            handler=handler, offball=offb,
                            ball=[round(b["xyz"][0], 2), round(b["xyz"][1], 2)] if b.get("xyz") else None))
# Between release and the ball entering the hoop (13586-13618, ball crosses the hoop plane z<10ft at 13619): freeze the values of release frame 13585 (the shooter teammates stay marked)
for f in range(13586, 13619):
    if 13585 in fbq:
        fbq[f] = dict(fbq[13585])
print(f"FBQ covered frames: {len(fbq)}/{len(need)}, video frames: {len(vframes)}")

# ---- Generate the DSHQ bin (whole possession) ----
roster_u = {}
for f in sorted(need):
    d = track[f]
    for ti, side in enumerate(("homePlayers", "awayPlayers")):
        for p in d[side]:
            pid = p["playerId"]
            if pid not in roster_u:
                roster_u[pid] = (int(p.get("jersey") or 0), ti)
rost = list(roster_u.items())
rost_idx = {pid: i for i, (pid, _) in enumerate(rost)}
buf = bytearray()
buf += b"DSHQ" + struct.pack("<H", 1) + struct.pack("<I", len(need)) + struct.pack("<B", 10) + struct.pack("<B", 25)
buf += struct.pack("<H", len(rost))
for pid, (jersey, team) in rost:
    buf += struct.pack("<IHB", pid, jersey, team)
def i16(v):
    v = int(round(v)); return max(-32768, min(32767, v))
for f in sorted(need):
    d = track[f]
    sc = d.get("shotClock")
    if sc is None:
        sc = onball[f]["sc"] if f in onball else 14.0
    buf += struct.pack("<I", d["frameIdx"])
    buf += struct.pack("<B", int(d.get("period") or 1))
    buf += struct.pack("<H", max(0, min(65535, int(round(d["gameClock"] * 10)))))
    buf += struct.pack("<B", max(0, min(245, int(round(sc * 10)))))
    b = d.get("ball") or {}
    if b.get("xyz"):
        buf += struct.pack("<hhh", i16(b["xyz"][0] * 100), i16(b["xyz"][1] * 100), i16(b["xyz"][2] * 100))
    else:
        buf += struct.pack("<hhh", -32768, -32768, -32768)
    written = 0
    for side in ("homePlayers", "awayPlayers"):
        for p in d[side]:
            buf += struct.pack("<hh", i16(p["xyz"][0] * 100), i16(p["xyz"][1] * 100))
            buf += struct.pack("<H", max(0, min(65535, int(round((p.get("speed") or 0) * 100)))))
            buf += struct.pack("<B", rost_idx[p["playerId"]])
            written += 1
    while written < 10:   # pad to 10 players (subs/undetected frames)
        buf += struct.pack("<hh", -32768, -32768) + struct.pack("<H", 0) + struct.pack("<B", 0)
        written += 1
open(OUT + "/assets/demo_114086.bin", "wb").write(bytes(buf))
print(f"demo_114086.bin: {len(buf)} bytes, {len(need)} frames, {len(rost)} players in roster")

# ---- HTML copy ----
html = open(REF, encoding="utf-8").read()
one_shot = """const SHOTS = [{"frame":13585,"q":41.3,"outcome":true,"type":"jumper","x":-21.25,"y":11.93,"shooter":59156}];"""
html = re.sub(r"const SHOTS = \[.*?\];", one_shot, html, count=1, flags=re.S)
fbq_js = "const FBQ = " + json.dumps({str(k): {str(pid): q for pid, q in v.items()} for k, v in fbq.items()}) + ";\n"
pass_ints = sorted((t["startFrame"], t["endFrame"]) for t in ev["passes"]
                   if t.get("possessionId") == "possession-114086-1-15"
                   and t.get("startFrame") is not None and t.get("endFrame") is not None)
pass_js = ("const PASS_INT = " + json.dumps(pass_ints)
           + ";\nfunction passSourceFrozen(fi){ for (const p of PASS_INT) "
             "if (fi >= p[0] && fi < p[1]) { for (let s = p[0] - 1; s >= p[0] - 40; s--) "
             "if (FBQ[String(s)]) return s; return -1; } return -1; }\n"
           + "let OFF_TEAM = null;   // the offense is the team of this possession's shooter\n")
html = html.replace("function computeFrameQualities(i) {",
                    fbq_js + pass_js + "function computeFrameQualities(i) {", 1)

# Inject: only the holder same-team teammates show the off-ball model qsq; defenders/holder have no value; frozen to the pre-pass frame during a pass
idx = html.find("function computeFrameQualities(i) {")
idx2 = html.find("return out;", idx)
inject = """  const fi = GAME.frameIdx[i];
  const hIdx = GAME.handler[i];
  let fbm = FBQ[String(fi)];
  if (!fbm) {
    const pf = passSourceFrozen(fi);
    if (pf >= 0) fbm = FBQ[String(pf)];
  }
  let offTeam = OFF_TEAM;   // priority: the shooter's team is the offense
  if (offTeam === null && fbm) {
    for (const pidS of Object.keys(fbm)) {
      const ro = GAME.roster.find(r => String(r.pid) === pidS);
      if (ro) { offTeam = ro.team; break; }
    }
  }
  if (offTeam === null && hIdx >= 0) offTeam = getPlayer(i, hIdx).team;
  for (const e of out) {
    const p = getPlayer(i, e.k);
    if (!p) { e.q = null; continue; }
    if (offTeam === null) { e.q = null; continue; }
    if (p.team !== offTeam) { e.q = layers.qualityAway ? e.q : null; continue; }   // away team: shown only when its toggle is on
    e.q = (fbm && fbm[p.pid] !== undefined) ? fbm[p.pid] : null;
  }
"""
html = html[:idx2] + inject + html[idx2:]

# Rendering: smooth loop compatible with null
html = html.replace("""  for (let k = 0; k < GAME.nP; k++) {
    if (leap) { smoothQ[k] = qs[k].q; smoothX[k] = qs[k].x; }
    else { smoothQ[k] = lerp(smoothQ[k], qs[k].q, 0.28); smoothX[k] = lerp(smoothX[k], qs[k].x, 0.28); }
  }""",
"""  for (let k = 0; k < GAME.nP; k++) {
    const qv = qs[k].q;
    if (qv == null) { smoothQ[k] = null; }
    else if (leap || smoothQ[k] == null) { smoothQ[k] = qv; smoothX[k] = qs[k].x; }
    else { smoothQ[k] = lerp(smoothQ[k], qv, 0.28); smoothX[k] = lerp(smoothX[k], qs[k].x, 0.28); }
  }""", 1)
# Rendering: no value means no quality ring drawn (blue players quality halo hard-hidden)
html = html.replace("""    if (layers.quality) {
      const q = smoothQ[o.idx];
      const rp = o.foot;""",
"""    if (layers.qualityHome || layers.qualityAway) {
      const q = smoothQ[o.idx];
      if (q != null && (OFF_TEAM === null || (o.p.team === OFF_TEAM ? layers.qualityHome : layers.qualityAway))) {
      const rp = o.foot;""", 1)
html = html.replace("""      if (o.isHandler) {
        ctx.strokeStyle = qCss(q, .18); ctx.lineWidth = 5;
        ctx.beginPath(); ctx.ellipse(rp.x, rp.y, rw, rw * 0.34, 0, 0, TAU); ctx.stroke();
      }
    }
    drawBadge(o, smoothQ[o.idx], smoothX[o.idx], o.isHandler, selected === o.idx);""",
"""      if (o.isHandler) {
        ctx.strokeStyle = qCss(q, .18); ctx.lineWidth = 5;
        ctx.beginPath(); ctx.ellipse(rp.x, rp.y, rw, rw * 0.34, 0, 0, TAU); ctx.stroke();
      }
      }
    }
    drawBadge(o, smoothQ[o.idx], smoothX[o.idx], o.isHandler, selected === o.idx);""", 1)
# Defenders/misidentified holders get no badge: the ball-handling mark goes only to the holder of the team in the off-ball model snapshot
html = html.replace(
    "drawBadge(o, smoothQ[o.idx], smoothX[o.idx], o.isHandler, selected === o.idx);",
    "drawBadge(o, smoothQ[o.idx], smoothX[o.idx], isHandlerFor(o, i0, qs), selected === o.idx);", 1)
# Rendering: drawBadge handling of null (defenders have no value; the holder only shows the "ball-in-hand" mark)
html = html.replace("""  if (!head) return;
  if (!layers.quality) return;
  const far = h < 52;""",
"""  if (!head) return;
  if (!((OFF_TEAM !== null && p.team === OFF_TEAM) ? layers.qualityHome : layers.qualityAway)) return;
  if (OFF_TEAM !== null && p.team !== OFF_TEAM && !layers.qualityAway) return;
  const far = h < 52;""", 1)
# Blue jerseys (defenders) also get no "ball-in-hand" null box: double insurance (even when OFF_TEAM is missing)
html = html.replace("""  if (!head) return;
  if (!layers.quality) return;
  if (q == null) {""",
"""  if (!head) return;
  if (!layers.quality) return;
  if (OFF_TEAM !== null && p.team !== OFF_TEAM) return;
  if (q == null) {""", 1)
# Right feature panel: defenders are not part of the off-ball model (shown as N/A when selected)
html = html.replace("""  const p = getPlayer(i, selected), z = qs[selected];
  const on = z.side === 'on';""",
"""  const p = getPlayer(i, selected), z = qs[selected];
  const on = z.side === 'on';
  let _isDef = false;
  if (GAME.handler[i] >= 0) { const _hp = getPlayer(i, GAME.handler[i]); _isDef = _hp.team !== p.team; }
  if (_isDef) {
    $('#selJersey').textContent = p.jerseyNum || p.jersey;
    $('#selJersey').className = 'sel-avatar ' + (p.team === 0 ? 'home' : 'away');
    $('#selName').textContent = `${teamName(p.team)} #${p.jersey}`;
    $('#selMeta').textContent = 'Defender · not in the off-ball model';
    $('#selQ').textContent = '—';
    $('#selQ').style.color = 'var(--muted)';
    $('#selX').textContent = '—';
    $('#selSide').textContent = 'Defense · DEF';
    $('#selFactors').innerHTML = '<div class="note">Defenders get no shot-quality score (the off-ball model covers only the ball handler teammates)</div>';
    return;
  }""", 1)
# Right feature panel: green bar to the left, red bar to the right
html = html.replace(
    """<div class="tr"><i style="${pos ? 'left:50%' : `right:50%`};width:${w}%;background:${pos ? 'var(--green)' : 'var(--red)'};opacity:.8"></i></div>""",
    """<div class="tr"><i style="${pos ? 'right:50%' : `left:50%`};width:${w}%;background:${pos ? 'var(--green)' : 'var(--red)'};opacity:.8"></i></div>""", 1)
# Remove the reserved test-shot slot: hide the sidebar section + turn off the SLOT marker + clicks no longer place it
html = html.replace('''      <section class="sec">
        <div class="sec-title">Reserved test shot <span class="right">Custom</span></div>''',
'''      <section class="sec" style="display:none">
        <div class="sec-title">Reserved test shot <span class="right">Custom</span></div>''', 1)
html = html.replace("let showCustom = true;", "let showCustom = false;", 1)
html = html.replace("""  if (cp && Math.hypot(cp.x - mx, cp.y - my) < 30) { customDrag = true; e.preventDefault(); return; }""",
"""  if (showCustom && cp && Math.hypot(cp.x - mx, cp.y - my) < 30) { customDrag = true; e.preventDefault(); return; }""", 1)
html = html.replace("""  const hit = screenToCourt(mx, my);
  if (hit) {
    custom.x = clamp(hit.x, -46, 46); custom.y = clamp(hit.y, -24.5, 24.5);
    updateCustomUI(); toast('Test-shot marker moved · drag to keep adjusting');
  }""",
"""  const hit = screenToCourt(mx, my);
  if (hit && showCustom) {
    custom.x = clamp(hit.x, -46, 46); custom.y = clamp(hit.y, -24.5, 24.5);
    updateCustomUI(); toast('Test-shot marker moved · drag to keep adjusting');
  }""", 1)
# Map zoom sensitivity x3
html = html.replace("view.free.dist * Math.exp(-e.deltaY * 0.001)", "view.free.dist * Math.exp(-e.deltaY * 0.003)", 1)
# Put qSQ above the player head
html = html.replace("  const y = head.y - h * 0.20 - (far ? 12 : 20);", "  const y = head.y;", 1)
html = html.replace("""  ctx.strokeStyle = qCss(q, .35); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(bx, y + bh / 2); ctx.lineTo(bx, head.y - h * 0.04); ctx.stroke();
  ctx.shadowColor = qCss(q, .55); ctx.shadowBlur = isHandler ? 16 : 9;""",
"""  ctx.shadowColor = qCss(q, .55); ctx.shadowBlur = isHandler ? 16 : 9;""", 1)
html = html.replace("    const bw = 40, bh = 20, y2 = head.y - h * 0.20 - 20;", "    const bw = 40, bh = 20, y2 = head.y - 2;", 1)
# Leaderboard shows only the shooter + teammates (off-ball model objects); defenders never appear in the list
html = html.replace(
    "  const rows = qs.map((z, k) => ({ ...z, p: getPlayer(i, k) })).sort((a, b) => b.q - a.q);",
    "  const rows = qs.map((z, k) => ({ ...z, p: getPlayer(i, k) })).filter(z => z.q != null).sort((a, b) => b.q - a.q);", 1)
# ===== Touch two-finger gestures + rebindable keys =====
CSS_ADD = """
canvas{touch-action:none}
.kbind{border:1px solid rgba(255,255,255,.28);border-radius:6px;padding:3px 12px;color:var(--gold);cursor:pointer;font-weight:700;min-width:46px;text-align:center;background:rgba(255,255,255,.04);user-select:none}
.kbind.cap{border-color:var(--gold);background:rgba(242,181,68,.18);color:#fff}"""
html = html.replace("</style>", CSS_ADD + "\n</style>", 1)
SEC_KEYS = """      <section class="sec">
        <div class="sec-title">Keyboard & camera <span class="right">click, then press a new key</span></div>
        <div class="toggle"><span>Play / Pause</span><b class="kbind" data-act="play">Space</b></div>
        <div class="toggle"><span>Forward 1 frame</span><b class="kbind" data-act="fwd">→</b></div>
        <div class="toggle"><span>Back 1 frame</span><b class="kbind" data-act="back">←</b></div>
        <div class="toggle"><span>Forward 1 sec</span><b class="kbind" data-act="fwd1s">.</b></div>
        <div class="toggle"><span>Back 1 sec</span><b class="kbind" data-act="back1s">,</b></div>
        <div class="toggle"><span>Forward 5 sec</span><b class="kbind" data-act="fwd5s">]</b></div>
        <div class="toggle"><span>Back 5 sec</span><b class="kbind" data-act="back5s">[</b></div>
        <div class="toggle"><span>Zoom in</span><b class="kbind" data-act="zoomIn">W</b></div>
        <div class="toggle"><span>Zoom out</span><b class="kbind" data-act="zoomOut">S</b></div>
        <div class="toggle"><span>Pan left</span><b class="kbind" data-act="panLeft">A</b></div>
        <div class="toggle"><span>Pan right</span><b class="kbind" data-act="panRight">D</b></div>
        <div class="toggle"><span>Pan up</span><b class="kbind" data-act="panUp">Q</b></div>
        <div class="toggle"><span>Pan down</span><b class="kbind" data-act="panDown">E</b></div>
        <div class="toggle"><span>Reset view</span><b class="kbind" data-act="reset">R</b></div>
        <div class="note">Touch: two-finger spread to zoom in / pinch to zoom out / drag with two fingers to pan. Click a key to rebind it (stored in the browser). ←→ hold Shift for 1-second steps.</div>
      </section>
"""
html = html.replace("""        <div class="toggle"><span>Follow ball handler</span><div class="sw" data-toggle="follow"></div></div>
      </section>""",
"""        <div class="toggle"><span>Follow ball handler</span><div class="sw" data-toggle="follow"></div></div>
      </section>
""" + SEC_KEYS, 1)
JS_ADD = """
/* ===== Touch two-finger gestures + rebindable keys ===== */
const KEY_ACTS = { play: 'Space', fwd: 'ArrowRight', back: 'ArrowLeft', fwd1s: 'Period', back1s: 'Comma', fwd5s: 'BracketRight', back5s: 'BracketLeft', zoomIn: 'KeyW', zoomOut: 'KeyS', panLeft: 'KeyA', panRight: 'KeyD', panUp: 'KeyQ', panDown: 'KeyE', reset: 'KeyR' };
try { Object.assign(KEY_ACTS, JSON.parse(localStorage.getItem('halo_cam_keys') || '{}')); } catch (e) { }
let keyCapture = null;
const keyLabel = c => ({ Space: 'Space', ArrowRight: '→', ArrowLeft: '←', ArrowUp: '↑', ArrowDown: '↓', Period: '.', Comma: ',', Minus: '-', Equal: '=', BracketRight: ']', BracketLeft: '[' }[c] || (c || '').replace('Key', '').replace('Digit', ''));
function refreshKeyUI() {
  document.querySelectorAll('.kbind').forEach(b => {
    b.textContent = keyLabel(KEY_ACTS[b.dataset.act]);
    b.classList.toggle('cap', keyCapture === b.dataset.act);
  });
}
function ensureFree() {
  if (camMode !== 'free') {
    const dx = view.pos.x - view.target.x, dy = view.pos.y - view.target.y, dz = view.pos.z - view.target.z;
    const dist = Math.hypot(dx, dy, dz);
    view.free = { target: { ...view.target }, dist, yaw: Math.atan2(dy, dx), pitch: Math.asin(clamp(dz / dist, -1, 1)) };
    camMode = 'free'; setCamButton('');
  }
}
function camBasis() {
  const fr = view.free;
  const fx = Math.cos(fr.yaw) * Math.cos(fr.pitch), fy = Math.sin(fr.yaw) * Math.cos(fr.pitch), fz = Math.sin(fr.pitch);
  let rx = -fy, ry = fx; const rl = Math.hypot(rx, ry) || 1; rx /= rl; ry /= rl;
  const ux = -fz * ry, uy = fz * rx, uz = fx * ry - fy * rx;
  return { rx, ry, ux, uy, uz };
}
function camStep(act) {
  if (act === 'reset') { camMode = 'low'; view.free = null; setCamButton('low'); return; }
  ensureFree();
  const fr = view.free;
  if (act === 'zoomIn') fr.dist = clamp(fr.dist * 0.92, 12, 220);
  if (act === 'zoomOut') fr.dist = clamp(fr.dist * 1.087, 12, 220);
  const b = camBasis(), s = fr.dist * 0.012;
  if (act === 'panLeft') { fr.target.x += b.rx * s; fr.target.y += b.ry * s; }
  if (act === 'panRight') { fr.target.x -= b.rx * s; fr.target.y -= b.ry * s; }
  if (act === 'panUp') { fr.target.x += b.ux * s; fr.target.y += b.uy * s; fr.target.z += b.uz * s; }
  if (act === 'panDown') { fr.target.x -= b.ux * s; fr.target.y -= b.uy * s; fr.target.z -= b.uz * s; }
}
const touchPts = new Map();
let pinchState = null;
function isHandlerFor(o, i0, qs) {
  if (!o.isHandler) return false;
  let ot = null;
  for (let k = 0; k < GAME.nP; k++) if (qs[k] && qs[k].q != null) { ot = getPlayer(i0, k).team; break; }
  return ot !== null && getPlayer(i0, o.idx).team === ot;
}
"""
html = html.replace("boot();", JS_ADD + "boot();", 1)
# Two-finger gestures: pointerdown/move/up injection
html = html.replace("""  canvas._down = { x: mx, y: my, moved: 0 };
}""",
"""  touchPts.set(e.pointerId, { x: mx, y: my });
  if (touchPts.size === 2) {
    canvas._down = null; customDrag = false;
    const [a, b] = [...touchPts.values()];
    pinchState = { d: Math.hypot(a.x - b.x, a.y - b.y), cx: (a.x + b.x) / 2, cy: (a.y + b.y) / 2 };
    return;
  }
  canvas._down = { x: mx, y: my, moved: 0 };
}""", 1)
html = html.replace("""  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (customDrag) {""",
"""  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (touchPts.has(e.pointerId)) touchPts.set(e.pointerId, { x: mx, y: my });
  if (pinchState && touchPts.size === 2) {
    const [a, b] = [...touchPts.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y);
    const cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2;
    ensureFree();
    if (pinchState.d > 1 && d > 1) view.free.dist = clamp(view.free.dist * (pinchState.d / d), 12, 220);
    const fpx = (H * 0.5) / Math.tan(view.fov * DEG * 0.5);
    const s = view.free.dist / fpx;
    const bb = camBasis();
    const dx = (cx - pinchState.cx), dy = (cy - pinchState.cy);
    view.free.target.x += bb.rx * dx * s; view.free.target.y += bb.ry * dx * s;
    view.free.target.x -= bb.ux * dy * s; view.free.target.y -= bb.uy * dy * s; view.free.target.z -= bb.uz * dy * s;
    pinchState = { d, cx, cy };
    return;
  }
  if (customDrag) {""", 1)
html = html.replace("""function onPointerUp(e) {
  if (customDrag) { customDrag = false; return; }""",
"""function onPointerUp(e) {
  touchPts.delete(e.pointerId);
  if (pinchState && touchPts.size < 2) {
    pinchState = null; canvas._down = null;
    if (touchPts.size === 0) return;
  }
  if (customDrag) { customDrag = false; return; }""", 1)
# Keyboard: rebinding + camera actions
html = html.replace("""  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }""",
"""  if (keyCapture) {
    if (e.code === 'Escape') { keyCapture = null; refreshKeyUI(); return; }
    KEY_ACTS[keyCapture] = e.code; keyCapture = null;
    try { localStorage.setItem('halo_cam_keys', JSON.stringify(KEY_ACTS)); } catch (err) { }
    refreshKeyUI(); e.preventDefault(); return;
  }
  const _act = Object.keys(KEY_ACTS).find(k => KEY_ACTS[k] === e.code);
  if (_act) {
    e.preventDefault();
    if (_act === 'play') { togglePlay(); return; }
    if (_act === 'fwd') { seekTo(framePos + (e.shiftKey ? 25 : 1)); return; }
    if (_act === 'back') { seekTo(framePos - (e.shiftKey ? 25 : 1)); return; }
    if (_act === 'fwd1s') { seekTo(framePos + 25); return; }
    if (_act === 'back1s') { seekTo(framePos - 25); return; }
    if (_act === 'fwd5s') { seekTo(framePos + 125); return; }
    if (_act === 'back5s') { seekTo(framePos - 125); return; }
    camStep(_act); return;
  }
  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }""", 1)
# Remove hard-coded Space/arrow keys (now merged into the rebindable system)
html = html.replace("""  if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
  if (e.code === 'ArrowRight') { e.preventDefault(); seekTo(framePos + (e.shiftKey ? 25 : 1)); }
  if (e.code === 'ArrowLeft') { e.preventDefault(); seekTo(framePos - (e.shiftKey ? 25 : 1)); }
""", "", 1)
# Court: the holder is determined only by "the team in the off-ball model snapshot"; defenders are no longer drawn with the holder box/ball attraction
html = html.replace("""    players.push({ p, foot, head, h, depth: foot.z, idx: k, isHandler: k === GAME.handler[i0] });""",
"""    players.push({ p, foot, head, h, depth: foot.z, idx: k, offense: p.team === otTeam, isHandler: k === GAME.handler[i0] && otTeam !== null && p.team === otTeam });""", 1)
html = html.replace("""  const players = [];
  for (let k = 0; k < GAME.nP; k++) {""",
"""  let otTeam = OFF_TEAM;
  if (otTeam === null) for (let k = 0; k < GAME.nP; k++) if (qs[k] && qs[k].q != null) { otTeam = getPlayer(i0, k).team; break; }
  const players = [];
  for (let k = 0; k < GAME.nP; k++) {""", 1)
html = html.replace("""boot();
})();""",
"""document.querySelectorAll('.kbind').forEach(b => b.addEventListener('click', () => {
  keyCapture = keyCapture === b.dataset.act ? null : b.dataset.act;
  refreshKeyUI();
}));
refreshKeyUI();
boot();
})();""", 1)
# Offensive direction: the ball-holding team = offense (targets the opponent basket); correct att using the team of the off-ball model snapshot (HUD direction/hoop highlight/zone normalization)
html = html.replace("""  prepareGame(GAME);
  SHOT_EVENTS = (SHOTS || []).slice();""",
"""  prepareGame(GAME);
  for (const s of SHOT_EVENTS) {
    const _ro3 = GAME.roster.find(r => r.pid === s.shooter);
    if (_ro3) { OFF_TEAM = _ro3.team; break; }   // offense = the team of this possession's shooter
  }
  const _attMap = {};
  for (const s of SHOT_EVENTS) {
    const _ro = GAME.roster.find(r => r.pid === s.shooter);
    if (_ro && s.x !== undefined) _attMap[_ro.team] = (s.x < 0 ? -1 : 1);
  }
  if (Object.keys(_attMap).length) {
    for (let i = 0; i < GAME.n; i++) {
      const fbm = FBQ[String(GAME.frameIdx[i])];
      if (!fbm) continue;
      for (const pidS of Object.keys(fbm)) {
        const _ro2 = GAME.roster.find(r => String(r.pid) === pidS);
        if (_ro2 && _attMap[_ro2.team] !== undefined) { GAME.att[i] = _attMap[_ro2.team]; break; }
      }
    }
  }
  SHOT_EVENTS = (SHOTS || []).slice();""", 1)
# Defenders get no markings: jersey numbers are drawn only for the offense
html = html.replace("""  if (h > 46) {
    ctx.font = `700 ${Math.max(7, h * 0.115)}px Bahnschrift, "Segoe UI", sans-serif`;""",
"""  if (h > 46 && pr.offense) {
    ctx.font = `700 ${Math.max(7, h * 0.115)}px Bahnschrift, "Segoe UI", sans-serif`;""", 1)
# Layer toggles: quality halo and values -> separate home/away toggles
html = html.replace("""        <div class="toggle"><span>Quality halo & values</span><div class="sw on" data-toggle="quality"></div></div>""",
"""        <div class="toggle"><span>Home quality halo & values</span><div class="sw on" data-toggle="qualityHome"></div></div>
        <div class="toggle"><span>Away quality halo & values</span><div class="sw" data-toggle="qualityAway"></div></div>""", 1)
html = html.replace("let layers = { quality: true, heat: false, trail: true, lines: false, follow: false };",
"let layers = { qualityHome: true, qualityAway: false, heat: false, trail: true, lines: false, follow: false };", 1)
# Clear the quality cache when a toggle switches so the home/away toggles take effect immediately
html = html.replace("""  s.onclick = () => { layers[k] = !layers[k]; s.classList.toggle('on', layers[k]); };""",
"""  s.onclick = () => { layers[k] = !layers[k]; s.classList.toggle('on', layers[k]); if (k === 'qualityHome' || k === 'qualityAway') { qCache.clear(); smoothQ.fill(0); lastQFrame = -1; } };""", 1)
# Away team does not compute shot quality by default (skipped while the toggle is off); computed only when the away toggle is on
html = html.replace("""    const me = players[k];
    const mates = players.filter(q => q.team === me.team);""",
"""    const me = players[k];
    if (!layers.qualityAway && OFF_TEAM !== null && me.team !== OFF_TEAM) { out.push({ q: null, k, side: (k === h) ? 'on' : 'off', region: 'def' }); continue; }
    const mates = players.filter(q => q.team === me.team);""", 1)
# Swap DEMO_B64 for the new bin
import base64 as b64m
raw = open(OUT + "/assets/demo_114086.bin", "rb").read()
b64 = b64m.b64encode(gzip.compress(raw)).decode()
html, n = re.subn(r'const DEMO_B64 = "[A-Za-z0-9+/=]+";', f'const DEMO_B64 = "{b64}";', html, count=1)
out_html = OUT + "/shot_quality_court_demo.html"
open(out_html, "w", encoding="utf-8").write(html)
print("HTML:", out_html, "| pass intervals:", pass_ints, "| FBQ:", "const FBQ = " in html, "| DEMO_B64:", n)

# ---- Video frame data ----
json.dump({"game": 114086, "fps": 25, "clips": [{"name": "possession-114086-1-15",
          "kind": "One possession · continuous passes into a catch-and-shoot three made", "frames": vframes}]},
          open(OUT + "/clip_data.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("clip_data.json:", len(vframes), "frames (video key segment)")
