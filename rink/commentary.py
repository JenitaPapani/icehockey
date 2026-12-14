"""Play-by-play text for rink events.

The server writes every event twice: as structured fields (type, team,
player, location ...) and as a short, slightly colourful sentence. The
sentences are deliberately *unstructured* -- they are the raw material for
the post-game "Intelligence Pipeline" (lessons 40-43 and 61-62), where an
LLM must turn messy commentary back into typed data.
"""

from __future__ import annotations

import math
import random

from rink.config import CONFIG, attacked_net

_rng = random.Random(7)


def shot_location(x: float, y: float, team: str) -> str:
    """Classify where a shot was taken from, from the shooter's perspective.

    Returns one of: slot, left_circle, right_circle, point, behind_net,
    long_range.
    """
    net = attacked_net(team)
    attacking_right = net["x"] > CONFIG.CENTER_X
    depth = (net["x"] - x) if attacking_right else (x - net["x"])  # >0 in front of net
    lateral = y - net["y"]
    if depth < 0:
        return "behind_net"
    # Offensive zone runs from the blue line to the goal line (~360 px deep)
    zone_depth = CONFIG.GOAL_LINE_RIGHT - CONFIG.BLUE_LINE_RIGHT
    if depth > zone_depth:
        return "long_range"
    if depth > zone_depth - 90:
        return "point"
    if math.hypot(depth, lateral) < 170 and abs(lateral) < 75:
        return "slot"
    # shooter's left: for Red (facing +x) that is smaller y; for Blue it is larger y
    on_left = lateral < 0 if attacking_right else lateral > 0
    return "left_circle" if on_left else "right_circle"


def zone_for(x: float, team: str) -> str:
    """defensive / neutral / offensive zone relative to *team*."""
    left_zone = x < CONFIG.BLUE_LINE_LEFT
    right_zone = x > CONFIG.BLUE_LINE_RIGHT
    if not left_zone and not right_zone:
        return "neutral"
    own_side_left = team == "Red"
    if left_zone:
        return "defensive" if own_side_left else "offensive"
    return "offensive" if own_side_left else "defensive"


_PRETTY_LOC = {
    "slot": "the slot",
    "left_circle": "the left circle",
    "right_circle": "the right circle",
    "point": "the point",
    "behind_net": "behind the net",
    "long_range": "way out past the blue line",
}


def _pick(options: list[str]) -> str:
    return _rng.choice(options)


def describe(event_type: str, **kw) -> str:
    """Return a commentary sentence for an event."""
    p = kw.get("player", "Someone")
    other = kw.get("other", "")
    loc = _PRETTY_LOC.get(kw.get("location", ""), kw.get("location", ""))
    team = kw.get("team", "")

    if event_type == "faceoff":
        return f"Puck drops at {kw.get('spot', 'centre ice')}."
    if event_type == "period_start":
        return f"Period {kw.get('period')} is under way!"
    if event_type == "period_end":
        return f"That's the end of period {kw.get('period')}. {kw.get('score_text', '')}".strip()
    if event_type == "game_end":
        return f"FINAL: {kw.get('score_text', '')}"
    if event_type == "shot":
        return _pick([
            f"{p} lets one rip from {loc}!",
            f"{p} winds up from {loc} and fires.",
            f"Shot by {p} from {loc}.",
        ])
    if event_type == "save":
        return _pick([
            f"Big save by {p}! Nothing doing for {other}.",
            f"{p} gloves it down -- {other} denied.",
            f"{p} smothers the shot from {other}.",
        ])
    if event_type == "goal":
        assists = kw.get("assists") or []
        a_txt = f" Assisted by {', '.join(assists)}." if assists else " Unassisted."
        return _pick([
            f"GOAL! {p} scores from {loc} for {team}!{a_txt}",
            f"SCORES! {p} beats the goalie from {loc}!{a_txt}",
        ])
    if event_type == "block":
        return f"{p} gets in the lane and blocks the shot from {other}."
    if event_type == "miss":
        return _pick([
            f"{p} misses the net from {loc}.",
            f"Wide! {p} can't hit the target from {loc}.",
        ])
    if event_type == "pass":
        return f"{p} feeds it over to {other}." if other else f"{p} chips it ahead."
    if event_type == "turnover":
        return _pick([
            f"{p} coughs it up -- {other} picks the pocket.",
            f"Giveaway by {p}, {other} takes over.",
            f"{other} strips {p} of the puck.",
        ])
    if event_type == "check":
        return _pick([
            f"BIG HIT! {p} lines up {other} and the puck squirts loose.",
            f"{p} rubs {other} off the puck along the boards.",
        ])
    if event_type == "whistle":
        return f"Whistle -- {p} freezes the puck. Faceoff coming."
    return f"{event_type}: {p}"
