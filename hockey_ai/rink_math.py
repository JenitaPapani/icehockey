"""Rink geometry for agents -- plain Python, no LLM.

LLMs are bad at arithmetic ("they jump to conclusions"), so every agent
pre-computes distances, unit vectors, shooting lanes and open teammates
here and hands the model a short, readable situation report. In the LCEL
chain this function is wrapped in a ``RunnableLambda`` (Lesson 20-24).

Kept independent of the ``rink`` package on purpose: an agent may run on
another laptop that only has ``hockey_ai`` installed.
"""

from __future__ import annotations

import math
from typing import Optional

WIDTH, HEIGHT = 1200.0, 600.0
CENTER_X, CENTER_Y = 600.0, 300.0
GOAL_LINE = {"Red": 90.0, "Blue": 1110.0}       # net each team DEFENDS
BLUE_LINE = {"Red": 450.0, "Blue": 750.0}       # each team's own blue line
SHOOTING_RANGE = 330.0
CHECK_RANGE = 34.0
CARRY_RANGE = 22.0


def other(team: str) -> str:
    return "Blue" if team == "Red" else "Red"


def own_net(team: str) -> tuple[float, float]:
    return GOAL_LINE[team], CENTER_Y


def target_net(team: str) -> tuple[float, float]:
    return GOAL_LINE[other(team)], CENTER_Y


def dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def unit(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    d = dist(x1, y1, x2, y2)
    if d < 1e-6:
        return 0.0, 0.0
    return round((x2 - x1) / d, 3), round((y2 - y1) / d, 3)


def zone(x: float, team: str) -> str:
    if team == "Red":
        return "defensive" if x < 450 else "offensive" if x > 750 else "neutral"
    return "defensive" if x > 750 else "offensive" if x < 450 else "neutral"


def _point_segment_distance(px, py, ax, ay, bx, by) -> float:
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom == 0:
        return dist(px, py, ax, ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    return dist(px, py, ax + t * abx, ay + t * aby)


def lane_is_clear(ax, ay, bx, by, blockers: list[dict], margin: float = 26.0) -> bool:
    return all(_point_segment_distance(b["x"], b["y"], ax, ay, bx, by) > margin for b in blockers)


def analyze(state: dict, team: str, position: str) -> dict:
    """Situation report for one player from a GET /api/state snapshot."""
    players = state.get("players", {}) or {}
    me_key = f"{team}_{position}"
    me = players.get(me_key)
    on_ice = me is not None
    if me is None:
        from_x = 450.0 if team == "Red" else 750.0
        me = {"x": from_x, "y": CENTER_Y, "vx": 0.0, "vy": 0.0}
    mx, my = float(me["x"]), float(me["y"])

    puck = state.get("puck", {}) or {}
    px, py = float(puck.get("x", CENTER_X)), float(puck.get("y", CENTER_Y))
    pvx, pvy = float(puck.get("vx", 0.0)), float(puck.get("vy", 0.0))
    carrier = puck.get("carrier")

    if carrier == me_key:
        puck_status = "you"
    elif carrier and carrier.startswith(team + "_"):
        puck_status = "teammate"
    elif carrier:
        puck_status = "opponent"
    else:
        puck_status = "loose"

    # Lead a moving loose puck a little so we skate to where it is going
    lead = 12.0 if puck_status == "loose" else 0.0
    ix, iy = px + pvx * lead, py + pvy * lead
    ix, iy = min(max(ix, 20), WIDTH - 20), min(max(iy, 20), HEIGHT - 20)

    tnx, tny = target_net(team)
    onx, ony = own_net(team)
    teammates, opponents = [], []
    for key, p in players.items():
        if key == me_key:
            continue
        entry = {"key": key, "position": key.split("_", 1)[1], "x": float(p["x"]), "y": float(p["y"])}
        (teammates if key.startswith(team + "_") else opponents).append(entry)
    opp_skaters = [o for o in opponents if o["position"] != "Goalie"]

    for t in teammates:
        t["dist"] = round(dist(mx, my, t["x"], t["y"]), 1)
        t["open"] = all(dist(t["x"], t["y"], o["x"], o["y"]) > 60 for o in opponents)
        t["lane_clear"] = lane_is_clear(mx, my, t["x"], t["y"], opp_skaters)
        t["to_net"] = round(dist(t["x"], t["y"], tnx, tny), 1)

    dist_net = dist(mx, my, tnx, tny)
    shot_lane = lane_is_clear(mx, my, tnx, tny, opp_skaters)
    best_pass: Optional[dict] = None
    for t in sorted(teammates, key=lambda t: t["to_net"]):
        if t["position"] != "Goalie" and t["open"] and t["lane_clear"] and t["to_net"] < dist_net - 40:
            best_pass = t
            break

    nearest_opp = min(opponents, key=lambda o: dist(mx, my, o["x"], o["y"]), default=None)
    opp_carrier = next((o for o in opponents if o["key"] == carrier), None)
    carrier_dist = dist(mx, my, opp_carrier["x"], opp_carrier["y"]) if opp_carrier else None

    report = {
        "team": team,
        "position": position,
        "on_ice": on_ice,
        "me": {"x": round(mx, 1), "y": round(my, 1)},
        "zone": zone(mx, team),
        "puck": {"x": round(px, 1), "y": round(py, 1)},
        "puck_status": puck_status,
        "puck_carrier": carrier,
        "dist_to_puck": round(dist(mx, my, px, py), 1),
        "dir_to_puck": unit(mx, my, ix, iy),
        "puck_intercept": {"x": round(ix), "y": round(iy)},
        "target_net": {"x": tnx, "y": tny},
        "dist_to_target_net": round(dist_net, 1),
        "dir_to_target_net": unit(mx, my, tnx, tny),
        "shooting_lane_clear": shot_lane,
        "in_shooting_range": dist_net < SHOOTING_RANGE,
        "own_net": {"x": onx, "y": ony},
        "dist_to_own_net": round(dist(mx, my, onx, ony), 1),
        "teammates": [
            {k: t[k] for k in ("position", "dist", "open", "lane_clear", "to_net")} for t in teammates
        ],
        "best_pass": best_pass["position"] if best_pass else None,
        "nearest_opponent": (
            {"position": nearest_opp["position"], "dist": round(dist(mx, my, nearest_opp["x"], nearest_opp["y"]), 1)}
            if nearest_opp else None
        ),
        "opponent_carrier_dist": round(carrier_dist, 1) if carrier_dist is not None else None,
        "can_check": carrier_dist is not None and carrier_dist < CHECK_RANGE and position != "Goalie",
    }
    report["suggestion"] = suggest(report, state, opponents, teammates)
    return report


def suggest(r: dict, state: dict, opponents: list[dict], teammates: list[dict]) -> dict:
    """A sensible rule-based default. The LLM may follow it or overrule it."""
    team, position = r["team"], r["position"]
    mx, my = r["me"]["x"], r["me"]["y"]
    px, py = r["puck"]["x"], r["puck"]["y"]
    onx, ony = r["own_net"]["x"], r["own_net"]["y"]
    tnx, tny = r["target_net"]["x"], r["target_net"]["y"]

    def go(x, y, action="skate", why="", **kw):
        x = round(min(max(x, 15.0), WIDTH - 15.0))
        y = round(min(max(y, 15.0), HEIGHT - 15.0))
        return {"skate_to_x": x, "skate_to_y": y, "action": action, "why": why, **kw}

    if position == "Goalie":
        # Stay on the line between puck and net centre, just off the goal line
        sign = 1 if team == "Red" else -1
        gx = onx + sign * 28
        gy = CENTER_Y + max(-24.0, min(24.0, (py - CENTER_Y) * 0.25))
        if r["puck_status"] == "you":
            if r["best_pass"]:
                return go(gx, gy, "pass", "clear it to an open teammate", pass_to=r["best_pass"])
            clear = [t for t in teammates if t["position"] != "Goalie" and t["lane_clear"] and t["open"]]
            if clear:
                tgt = min(clear, key=lambda t: t["to_net"])
                return go(gx, gy, "pass", "move it up ice through a clear lane", pass_to=tgt["position"])
            return go(gx, gy, why="no safe pass: freeze the puck for a faceoff")
        return go(gx, gy, why="square up between the puck and the net")

    if r["puck_status"] == "you":
        if r["in_shooting_range"] and r["shooting_lane_clear"]:
            target = "top" if my > CENTER_Y else "bottom"   # aim far side
            crease_x = tnx + (60 if team == "Blue" else -60)   # then crash the crease for a rebound
            return go(crease_x, tny, "shoot", "clear lane and in range: shoot far side", shot_target=target, power=0.9)
        if r["best_pass"]:
            return go(tnx, tny, "pass", "teammate is open and closer to the net", pass_to=r["best_pass"])
        # drive to the side of the net you are already on
        front_x = tnx + (70 if team == "Blue" else -70)
        aim_y = tny + (60 if my > tny else -60)
        return go(front_x, aim_y, why="carry the puck toward the net")

    sign = 1 if team == "Red" else -1   # +1 = attacking towards larger x
    closer_mate = any(
        t["position"] != "Goalie" and dist(t["x"], t["y"], px, py) < r["dist_to_puck"] - 50
        for t in teammates
    )

    if r["puck_status"] == "opponent":
        if r["can_check"]:
            return go(px, py, "check", "opponent carrier within reach: hit him")
        if position == "Wing" and closer_mate:
            lane_y = 150.0 if py > CENTER_Y else 450.0
            return go(px - sign * 120, lane_y, why="backcheck in my lane, a teammate is pressuring")
        if position == "Defense":
            # get between the puck carrier and our net
            bx = px + (onx - px) * 0.45
            by = py + (ony - py) * 0.45
            return go(bx, by, why="take away the middle between the puck and our net")
        return go(px, py, why="pressure the puck carrier")

    if r["puck_status"] == "teammate":
        if position == "Defense":
            if r["zone"] == "offensive":   # hold the opponent blue line (the point)
                hx = BLUE_LINE[other(team)] + (40 if team == "Red" else -40)
            else:                          # stay a little behind our own blue line
                hx = BLUE_LINE[team] + (-90 if team == "Red" else 90)
            return go(hx, CENTER_Y + (my - CENTER_Y) * 0.5, why="support from the back")
        # get open: centre to the slot, wing to the side away from the puck
        side = 0.0
        if position == "Wing":
            side = 110.0 if py < CENTER_Y else -110.0
        sx = tnx + (130 if team == "Blue" else -130)
        return go(sx, CENTER_Y + side, why="get open in front of the net for a pass")

    # loose puck
    if closer_mate and position == "Wing":
        lane_y = 150.0 if py > CENTER_Y else 450.0
        return go(min(max(px + sign * 140, 120), WIDTH - 120), lane_y, why="fill the lane ahead of the play")
    if closer_mate and position == "Defense":
        return go(min(max(px - sign * 170, 120), WIDTH - 120), CENTER_Y, why="stay back behind the play")
    ix, iy = r["puck_intercept"]["x"], r["puck_intercept"]["y"]
    if position == "Defense" and r["zone"] == "offensive" and r["dist_to_puck"] > 150:
        return go(BLUE_LINE[other(team)], CENTER_Y, why="hold the blue line")
    return go(ix, iy, why="win the loose puck")


def format_situation(r: dict, state: dict) -> str:
    """Compact, human-readable situation report (the HumanMessage body)."""
    clock = float(state.get("clock", 0) or 0)
    m, s = divmod(int(clock), 60)
    score = state.get("score", {"Red": 0, "Blue": 0})
    us, them = score.get(r["team"], 0), score.get(other(r["team"]), 0)
    players = state.get("players", {}) or {}
    mates = []
    for t in r["teammates"]:
        p = players.get(f"{r['team']}_{t['position']}", {})
        mates.append(f"{t['position']} at ({p.get('x', 0):.0f}, {p.get('y', 0):.0f}) "
                     f"{'open' if t['open'] else 'covered'}, lane {'clear' if t['lane_clear'] else 'blocked'}")
    sug = r["suggestion"]
    extra = ""
    if sug.get("action") == "pass":
        extra = f", pass_to={sug.get('pass_to')}"
    if sug.get("action") == "shoot":
        extra = f", shot_target={sug.get('shot_target')}"
    nearest = r["nearest_opponent"]
    carrier = f" ({r['puck_carrier']})" if r["puck_carrier"] and r["puck_status"] != "you" else ""
    lines = [
        f"GAME: {state.get('match_state', '?')}, period {state.get('period', 1)}, {m}:{s:02d} left. "
        f"Score us {us} - {them} them.",
        f"YOU: {r['team']} {r['position']} at ({r['me']['x']:.0f}, {r['me']['y']:.0f}), {r['zone']} zone.",
        f"PUCK: at ({r['puck']['x']:.0f}, {r['puck']['y']:.0f}), held by: {r['puck_status']}{carrier}, "
        f"{r['dist_to_puck']:.0f}px from you. To reach it skate to ({r['puck_intercept']['x']}, {r['puck_intercept']['y']}).",
        f"ATTACK NET: at ({r['target_net']['x']:.0f}, 300), {r['dist_to_target_net']:.0f}px away, "
        f"in range: {'YES' if r['in_shooting_range'] else 'NO'}, lane: {'CLEAR' if r['shooting_lane_clear'] else 'BLOCKED'}.",
        f"OWN NET: at ({r['own_net']['x']:.0f}, 300), {r['dist_to_own_net']:.0f}px away.",
        f"TEAMMATES: {'; '.join(mates) or 'none on the ice'}. Best pass: {r['best_pass'] or 'none'}.",
        f"NEAREST OPPONENT: {nearest['position']} {nearest['dist']:.0f}px away." if nearest else "NEAREST OPPONENT: none.",
        f"CAN CHECK the carrier now: {'YES' if r['can_check'] else 'NO'}.",
        f"RULE-BASED HINT: action={sug['action']}{extra}, skate_to=({sug['skate_to_x']}, {sug['skate_to_y']}) - {sug['why']}.",
    ]
    return "\n".join(lines)
