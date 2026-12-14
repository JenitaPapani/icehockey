"""Game state for The Rink.

Holds the data model (players, puck, events, score) plus the thread-safe
``StateManager`` used by the API, physics and renderer threads.

Puck actions (shoot / pass / check) are resolved here, at the moment an
agent submits them. Continuous motion (skating, gliding, bounces, saves,
goals) is the physics engine's job -- see ``rink/physics.py``.
"""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from rink import commentary
from rink.config import (
    CONFIG,
    DEFAULT_POSITIONS,
    FACEOFF_DOTS,
    attacked_net,
)


class Phase(Enum):
    WAITING = "Waiting"            # pre-game lobby: skaters may warm up, puck is locked
    PLAYING = "Playing"
    GOAL = "Goal"                  # short celebration pause
    INTERMISSION = "Intermission"  # between periods
    FINAL = "Final"


@dataclass
class Puck:
    x: float = CONFIG.CENTER_X
    y: float = CONFIG.CENTER_Y
    vx: float = 0.0
    vy: float = 0.0
    carrier: Optional[str] = None      # player key, e.g. "Red_Center"
    last_touch: Optional[str] = None
    last_touch_team: Optional[str] = None
    released_as: Optional[str] = None  # "shot" / "pass" while the puck travels


@dataclass
class Player:
    key: str
    team: str
    position: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    display_name: str = ""
    cmd_dx: float = 0.0
    cmd_dy: float = 0.0
    cmd_expires: float = 0.0           # sim-time when the skate command lapses
    target: Optional[tuple] = None     # (x, y) the skater steers to and stops at
    cooldown_until: float = 0.0        # cannot gather the puck before this time
    last_seen: float = 0.0
    stats: dict = field(default_factory=lambda: {
        "goals": 0, "assists": 0, "shots": 0, "saves": 0, "hits": 0,
        "passes": 0, "turnovers": 0, "blocks": 0,
    })

    @property
    def is_goalie(self) -> bool:
        return self.position == "Goalie"

    @property
    def radius(self) -> float:
        return CONFIG.GOALIE_RADIUS if self.is_goalie else CONFIG.PLAYER_RADIUS


@dataclass
class Event:
    idx: int
    sim_time: float
    period: int
    clock: float
    type: str
    team: str = ""
    player: str = ""
    text: str = ""
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        m, s = divmod(int(max(self.clock, 0)), 60)
        return {
            "idx": self.idx,
            "period": self.period,
            "clock": f"{m}:{s:02d}",
            "type": self.type,
            "team": self.team,
            "player": self.player,
            "text": self.text,
            "detail": self.detail,
        }


@dataclass
class GameState:
    phase: Phase = Phase.WAITING
    period: int = 1
    clock: float = CONFIG.PERIOD_LENGTH
    score: dict = field(default_factory=lambda: {"Red": 0, "Blue": 0})
    shots: dict = field(default_factory=lambda: {"Red": 0, "Blue": 0})
    puck: Puck = field(default_factory=Puck)
    players: dict = field(default_factory=dict)   # key -> Player
    events: list = field(default_factory=list)    # list[Event]
    sim_time: float = 0.0
    pause_remaining: float = 0.0
    possession_chain: list = field(default_factory=list)  # keys, current possessing team
    last_touch_by_team: dict = field(default_factory=dict)  # team -> last player key to touch it
    pending_shot: Optional[dict] = None
    goalie_hold: float = 0.0
    banner: str = ""
    banner_until: float = 0.0
    game_number: int = 1


def player_key(team: str, position: str) -> str:
    return f"{team}_{position}"


def default_xy(team: str, position: str) -> tuple[float, float]:
    team_map = DEFAULT_POSITIONS.get(team, DEFAULT_POSITIONS["Red"])
    if position in team_map:
        return team_map[position]
    return (450.0, 300.0) if team == "Red" else (750.0, 300.0)


class StateManager:
    """Thread-safe wrapper around ``GameState``."""

    def __init__(self, seed: int = 42) -> None:
        self._state = GameState()
        self._lock = threading.RLock()
        self._event_counter = 0
        self.rng = random.Random(seed)
        self.previous_game: Optional[dict] = None

    # -- locking -------------------------------------------------------------
    @property
    def state(self) -> GameState:
        return self._state

    def acquire(self, timeout: float = CONFIG.LOCK_TIMEOUT) -> bool:
        return self._lock.acquire(timeout=timeout)

    def release(self) -> None:
        self._lock.release()

    # -- helpers -----------------------------------------------------------------
    def name_of(self, key: Optional[str]) -> str:
        if not key:
            return "Unknown"
        p = self._state.players.get(key)
        return p.display_name if p else key

    def log_event(self, etype: str, team: str = "", player: str = "", **detail) -> Event:
        """Append an event (caller holds the lock)."""
        s = self._state
        self._event_counter += 1
        text = commentary.describe(etype, player=self.name_of(player) if player else "", team=team, **detail)
        ev = Event(
            idx=self._event_counter,
            sim_time=s.sim_time,
            period=s.period,
            clock=s.clock,
            type=etype,
            team=team,
            player=self.name_of(player) if player else "",
            text=text,
            detail={k: v for k, v in detail.items() if k != "other_key"},
        )
        s.events.append(ev)
        if len(s.events) > CONFIG.MAX_EVENTS:
            del s.events[: len(s.events) - CONFIG.MAX_EVENTS]
        return ev

    def set_banner(self, text: str, seconds: float = 2.0) -> None:
        self._state.banner = text
        self._state.banner_until = self._state.sim_time + seconds

    def score_text(self) -> str:
        s = self._state.score
        return f"Red {s['Red']} - {s['Blue']} Blue"

    # -- snapshots ------------------------------------------------------------------
    def read_snapshot(self) -> dict:
        if not self.acquire():
            raise TimeoutError("Failed to acquire state lock")
        try:
            s = self._state
            players = {}
            for key, p in s.players.items():
                players[key] = {
                    "x": round(p.x, 1), "y": round(p.y, 1),
                    "vx": round(p.vx, 2), "vy": round(p.vy, 2),
                    "team": p.team, "position": p.position,
                    "name": p.display_name,
                    "has_puck": s.puck.carrier == key,
                }
            last = s.events[-1].text if s.events else ""
            return {
                "match_state": s.phase.value,
                "period": s.period,
                "periods_total": CONFIG.PERIODS,
                "clock": round(s.clock, 1),
                "score": dict(s.score),
                "shots": dict(s.shots),
                "puck": {
                    "x": round(s.puck.x, 1), "y": round(s.puck.y, 1),
                    "vx": round(s.puck.vx, 2), "vy": round(s.puck.vy, 2),
                    "carrier": s.puck.carrier,
                    "last_touch_team": s.puck.last_touch_team,
                },
                "players": players,
                "last_event": last,
                "event_count": self._event_counter,
            }
        finally:
            self.release()

    def events_since(self, since: int = 0) -> list[dict]:
        if not self.acquire():
            raise TimeoutError("Failed to acquire state lock")
        try:
            return [e.to_dict() for e in self._state.events if e.idx > since]
        finally:
            self.release()

    # -- agent actions ------------------------------------------------------------------
    def apply_action(
        self,
        team: str,
        position: str,
        skate: Optional[dict] = None,
        action: str = "skate",
        pass_to: Optional[str] = None,
        shot_target: str = "middle",
        power: float = 0.8,
        agent_name: str = "",
        skate_to: Optional[dict] = None,
    ) -> dict:
        """Apply one agent decision. Caller must hold the lock.

        Movement: ``skate_to`` = {"x", "y"} steers to a point and stops there
        (preferred); otherwise ``skate`` = {"dx", "dy"} is a direction held for
        ACTION_TTL seconds.
        """
        s = self._state
        key = player_key(team, position)
        display = f"{agent_name.strip()} ({position})" if agent_name and agent_name.strip() else key

        if key not in s.players:
            x, y = default_xy(team, position)
            s.players[key] = Player(key=key, team=team, position=position, x=x, y=y, display_name=display)
        p = s.players[key]
        if agent_name and agent_name.strip():
            p.display_name = display
        p.last_seen = s.sim_time

        # Movement command (persists for ACTION_TTL seconds; ice lets you glide after)
        p.target = None
        if skate_to and skate_to.get("x") is not None and skate_to.get("y") is not None:
            tx = _clamp(_num(skate_to.get("x"), p.x), 0.0, CONFIG.WIDTH)
            ty = _clamp(_num(skate_to.get("y"), p.y), 0.0, CONFIG.HEIGHT)
            p.target = (tx, ty)
            p.cmd_dx = p.cmd_dy = 0.0
        else:
            skate = skate or {}
            dx = _clamp(_num(skate.get("dx", 0.0)), -1.0, 1.0)
            dy = _clamp(_num(skate.get("dy", 0.0)), -1.0, 1.0)
            mag = math.hypot(dx, dy)
            if mag > 1.0:
                dx, dy = dx / mag, dy / mag
            p.cmd_dx, p.cmd_dy = dx, dy
        p.cmd_expires = s.sim_time + CONFIG.ACTION_TTL

        result = "skating"
        action = (action or "skate").lower()
        if s.phase != Phase.PLAYING:
            if action != "skate":
                result = f"{action} ignored ({s.phase.value})"
        elif action == "shoot":
            result = self._shoot(p, shot_target, power)
        elif action == "pass":
            result = self._pass(p, pass_to)
        elif action == "check":
            result = self._check(p)

        return {"status": "ok", "player": key, "result": result}

    # puck mechanics ---------------------------------------------------------------
    def _controls_puck(self, p: Player) -> bool:
        puck = self._state.puck
        if puck.carrier == p.key:
            return True
        if puck.carrier is None and s_dist(p.x, p.y, puck.x, puck.y) < CONFIG.SHOOT_RANGE:
            return True
        return False

    def _release(self, p: Player, vx: float, vy: float, kind: str) -> None:
        s = self._state
        puck = s.puck
        puck.carrier = None
        # start the puck just in front of the stick so it does not re-collide
        speed = math.hypot(vx, vy) or 1.0
        puck.x = p.x + vx / speed * (p.radius + 8)
        puck.y = p.y + vy / speed * (p.radius + 8)
        puck.vx, puck.vy = vx, vy
        puck.last_touch, puck.last_touch_team = p.key, p.team
        puck.released_as = kind
        p.cooldown_until = s.sim_time + CONFIG.RELEASE_COOLDOWN
        _touch_chain(s, p)

    def _shoot(self, p: Player, shot_target: str, power: float) -> str:
        if not self._controls_puck(p):
            return "shoot failed: you do not have the puck"
        s = self._state
        net = attacked_net(p.team)
        offset = {"top": -0.7, "middle": 0.0, "bottom": 0.7}.get(shot_target, 0.0)
        ty = net["y"] + offset * CONFIG.NET_HALF_WIDTH + self.rng.uniform(-9, 9)
        tx = net["x"] + (6 if net["x"] > CONFIG.CENTER_X else -6)
        power = _clamp(_num(power, 0.8), 0.0, 1.0)
        speed = CONFIG.SHOT_MIN_SPEED + power * (CONFIG.SHOT_MAX_SPEED - CONFIG.SHOT_MIN_SPEED)
        d = s_dist(p.x, p.y, tx, ty) or 1.0
        loc = commentary.shot_location(p.x, p.y, p.team)
        self._release(p, (tx - p.x) / d * speed, (ty - p.y) / d * speed, "shot")
        s.shots[p.team] += 1
        p.stats["shots"] += 1
        s.pending_shot = {"shooter": p.key, "team": p.team, "t": s.sim_time, "location": loc}
        self.log_event("shot", team=p.team, player=p.key, location=loc, power=round(power, 2))
        return f"shot from {loc}"

    def _pass(self, p: Player, pass_to: Optional[str]) -> str:
        if not self._controls_puck(p):
            return "pass failed: you do not have the puck"
        s = self._state
        target = s.players.get(player_key(p.team, pass_to)) if pass_to else None
        if target is None or target.key == p.key:
            # No valid teammate: dump it deep into the attacking zone
            net = attacked_net(p.team)
            tx = net["x"] + (60 if net["x"] > CONFIG.CENTER_X else -60)
            ty = CONFIG.CENTER_Y + (160 if p.y > CONFIG.CENTER_Y else -160)
            other = ""
            result = "dump-in (no such teammate)"
        else:
            lead = 12.0  # aim where the teammate will be
            tx, ty = target.x + target.vx * lead, target.y + target.vy * lead
            other = target.display_name
            result = f"pass to {target.position}"
        d = s_dist(p.x, p.y, tx, ty) or 1.0
        speed = min(CONFIG.PASS_SPEED, 6.0 + d / 30.0)
        self._release(p, (tx - p.x) / d * speed, (ty - p.y) / d * speed, "pass")
        p.stats["passes"] += 1
        self.log_event("pass", team=p.team, player=p.key, other=other)
        return result

    def _check(self, p: Player) -> str:
        s = self._state
        puck = s.puck
        if puck.carrier is None:
            return "check: nobody has the puck"
        victim = s.players.get(puck.carrier)
        if victim is None or victim.team == p.team:
            return "check: your team has the puck"
        if s_dist(p.x, p.y, victim.x, victim.y) > CONFIG.CHECK_RANGE:
            return "check missed: too far away"
        if victim.is_goalie:
            return "check refused: goalies are off-limits"
        # Knock the puck loose, roughly in the checker's skating direction
        ang = math.atan2(victim.y - p.y, victim.x - p.x) + self.rng.uniform(-0.8, 0.8)
        puck.carrier = None
        # nobody "owns" a loose puck after a hit (the turnover is logged here)
        puck.last_touch, puck.last_touch_team, puck.released_as = None, None, None
        puck.vx, puck.vy = math.cos(ang) * 4.0, math.sin(ang) * 4.0
        victim.cooldown_until = s.sim_time + CONFIG.CHECK_COOLDOWN
        victim.vx *= 0.3
        victim.vy *= 0.3
        p.stats["hits"] += 1
        victim.stats["turnovers"] += 1
        self.log_event("check", team=p.team, player=p.key, other=victim.display_name)
        return "check landed: puck is loose"

    # -- resets ------------------------------------------------------------------------
    def faceoff(self, spot: str = "center") -> None:
        s = self._state
        x, y = FACEOFF_DOTS.get(spot, FACEOFF_DOTS["center"])
        # a slightly random drop decides who wins the draw
        x += self.rng.uniform(-8.0, 8.0)
        y += self.rng.uniform(-6.0, 6.0)
        s.puck = Puck(x=x, y=y)
        s.goalie_hold = 0.0
        s.pending_shot = None
        s.possession_chain = []
        self.log_event("faceoff", spot=spot.replace("_", " "))

    def reset_positions(self) -> None:
        for p in self._state.players.values():
            p.x, p.y = default_xy(p.team, p.position)
            p.vx = p.vy = 0.0
            p.cmd_dx = p.cmd_dy = 0.0
            p.target = None

    def start_game(self) -> bool:
        """Waiting/Final -> Playing (spacebar or POST /api/control/start)."""
        s = self._state
        if s.phase == Phase.FINAL:
            self.new_game()
        if s.phase == Phase.INTERMISSION:
            s.pause_remaining = 0.0
            return True
        if s.phase != Phase.WAITING:
            return False
        s.phase = Phase.PLAYING
        self.reset_positions()
        self.log_event("period_start", period=s.period)
        self.faceoff("center")
        return True

    def new_game(self) -> None:
        s = self._state
        self.previous_game = self.export_summary()
        players = s.players
        for p in players.values():
            for k in p.stats:
                p.stats[k] = 0
        number = s.game_number + 1
        self._state = GameState(players=players, game_number=number)
        self._event_counter = 0
        self.reset_positions()

    def export_summary(self) -> dict:
        s = self._state
        return {
            "game_number": s.game_number,
            "phase": s.phase.value,
            "score": dict(s.score),
            "shots": dict(s.shots),
            "players": {
                k: {"name": p.display_name, "team": p.team, "position": p.position, **p.stats}
                for k, p in s.players.items()
            },
            "events": [e.to_dict() for e in s.events],
        }


# -- module helpers ----------------------------------------------------------------
def s_dist(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x2 - x1, y2 - y1)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _num(v, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _touch_chain(s: GameState, p: Player) -> None:
    """Track consecutive touches by the team in possession (for assists)."""
    s.last_touch_by_team[p.team] = p.key
    chain = s.possession_chain
    if chain and s.players.get(chain[-1]) and s.players[chain[-1]].team != p.team:
        chain.clear()
    if not chain or chain[-1] != p.key:
        chain.append(p.key)
    del chain[:-4]
