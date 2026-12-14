"""Coach tools -- Lesson [50-52] The Blueprint of Autonomy.

"By themselves, language models cannot take actions." These ``@tool``
functions are the coach's hands and eyes. For each one:

* the decorator turns a Python function into an LLM-accessible tool,
* the docstring is what the model reads to decide *when* to use it,
* the type hints become a strict JSON schema for the arguments.

The model only *requests* a call (``tool_calls``); the function always runs
here, in our process ("The tool calling illusion").

Tools are created by a factory so they can read the live game through
closures, without global variables.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable

from langchain_core.tools import tool

from hockey_ai.rink_math import GOAL_LINE, other

StateProvider = Callable[[], dict]
EventsProvider = Callable[[], list]


def _entity_xy(state: dict, name: str) -> tuple[float, float] | None:
    n = name.strip()
    low = n.lower()
    if low == "puck":
        p = state.get("puck", {})
        return float(p.get("x", 600)), float(p.get("y", 300))
    for team in ("Red", "Blue"):
        if low in (f"{team.lower()}_net", f"{team.lower()} net"):
            return GOAL_LINE[team], 300.0
    players = state.get("players", {})
    for key, p in players.items():
        if key.lower() == low.replace(" ", "_"):
            return float(p["x"]), float(p["y"])
    return None


def tendencies_from_events(events: list, team: str) -> dict:
    """Deterministic scouting of the OPPONENT from the play-by-play."""
    opp = other(team)
    shot_locs = Counter()
    shooters = Counter()
    giveaways = Counter()
    goals_against_locs = Counter()
    for e in events:
        etype, eteam = e.get("type"), e.get("team")
        loc = (e.get("detail") or {}).get("location")
        if etype == "shot" and eteam == opp:
            shot_locs[loc] += 1
            shooters[e.get("player")] += 1
        if etype == "turnover" and eteam == opp:
            giveaways[e.get("player")] += 1
        if etype == "goal" and eteam == opp:
            goals_against_locs[loc] += 1
    return {
        "opponent": opp,
        "opponent_shot_locations": dict(shot_locs.most_common(3)),
        "opponent_top_shooters": dict(shooters.most_common(2)),
        "opponent_giveaways": dict(giveaways.most_common(2)),
        "goals_against_by_location": dict(goals_against_locs.most_common(3)),
    }


def make_coach_tools(team: str, state_provider: StateProvider, events_provider: EventsProvider) -> list:
    """Build the coach's toolbox bound to one team and the live game."""

    @tool
    def get_game_situation() -> str:
        """Use to get the score, period, time left, shots on goal and which team has the puck right now."""
        s = state_provider() or {}
        score, shots = s.get("score", {}), s.get("shots", {})
        clock = float(s.get("clock", 0) or 0)
        carrier = (s.get("puck") or {}).get("carrier") or "nobody (loose puck)"
        return (
            f"{team} is coached by you. Phase {s.get('match_state')}, period {s.get('period')} of "
            f"{s.get('periods_total', 3)}, {int(clock // 60)}:{int(clock % 60):02d} left. "
            f"Score Red {score.get('Red', 0)} - {score.get('Blue', 0)} Blue. "
            f"Shots Red {shots.get('Red', 0)} - {shots.get('Blue', 0)} Blue. Puck carrier: {carrier}."
        )

    @tool
    def get_player_positions() -> str:
        """Use to see where every player and the puck are on the 1200x600 rink (x right, y down)."""
        s = state_provider() or {}
        puck = s.get("puck", {})
        lines = [f"puck: ({puck.get('x')}, {puck.get('y')}) carrier={puck.get('carrier')}"]
        for key, p in sorted((s.get("players") or {}).items()):
            lines.append(f"{key}: ({p['x']:.0f}, {p['y']:.0f}){' HAS PUCK' if p.get('has_puck') else ''}")
        return "\n".join(lines)

    @tool
    def measure_distance(from_entity: str, to_entity: str) -> str:
        """Use when you need an exact distance in pixels between two things on the ice.

        Entities: 'puck', 'Red_net', 'Blue_net' or a player key such as 'Red_Center' or 'Blue_Goalie'.
        """
        s = state_provider() or {}
        a, b = _entity_xy(s, from_entity), _entity_xy(s, to_entity)
        if a is None or b is None:
            missing = from_entity if a is None else to_entity
            return f"Unknown entity '{missing}'. Use puck, Red_net, Blue_net or a key like Red_Center."
        return f"{from_entity} -> {to_entity}: {math.hypot(b[0] - a[0], b[1] - a[1]):.0f} px"

    @tool
    def get_recent_events(n: int = 8) -> str:
        """Use to read the latest play-by-play lines (goals, shots, saves, turnovers, hits). n = how many (max 20)."""
        events = events_provider() or []
        n = max(1, min(int(n), 20))
        tail = events[-n:]
        if not tail:
            return "No events yet."
        return "\n".join(f"P{e.get('period')} {e.get('clock')} {e.get('text')}" for e in tail)

    @tool
    def get_opponent_tendencies() -> str:
        """Use to scout the opponent: where they shoot from, who shoots most, who gives the puck away, where they score."""
        t = tendencies_from_events(events_provider() or [], team)
        return str(t)

    return [get_game_situation, get_player_positions, measure_distance, get_recent_events, get_opponent_tendencies]
