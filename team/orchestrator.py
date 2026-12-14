"""Multi-agent team: 1 Coach (ReAct agent) + 4 players (one batched LCEL call per cycle).

    players thread : Look -> Reflect -> chain.batch([G, D, C, W]) -> Act x4 -> Remember
    coach thread   : every N seconds -> ReAct agent with tools -> CoachPlan -> instructions

Batching (Lessons 10-16 and 20-24) is the key difference from the soccer
reference: instead of four threads making four separate calls, the four
decisions run in parallel inside ONE ``.batch()`` call, so total latency is
max(call) rather than sum(calls).

A shared rate limiter keeps the team within the requests-per-minute budget of
a hosted NIM key.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from hockey_ai.coach_agent import Coach, CoachResult
from hockey_ai.memory import ChatHistory, EpisodicMemory
from hockey_ai.mock_brain import rule_based_action
from hockey_ai.rink_client import RinkClient
from hockey_ai.rink_math import analyze
from hockey_ai.schemas import GLIDE_ACTION, POSITIONS, CoachPlan, HockeyAction
from player.agent_loop import NON_PLAYING, compact_turn

log = logging.getLogger("hockey.team")


class RateLimiter:
    """Sliding-window limiter: at most ``rpm`` LLM requests in any 60 s."""

    def __init__(self, rpm: int = 40) -> None:
        self.rpm = max(1, int(rpm))
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, n: int = 1, stop: Optional[threading.Event] = None) -> bool:
        n = min(n, self.rpm)
        while True:
            with self._lock:
                now = time.time()
                while self._calls and now - self._calls[0] > 60:
                    self._calls.popleft()
                if len(self._calls) + n <= self.rpm:
                    self._calls.extend([now] * n)
                    return True
                wait = 60 - (now - self._calls[0]) + 0.05
            if stop is not None and stop.wait(min(wait, 1.0)):
                return False
            if stop is None:
                time.sleep(min(wait, 1.0))

    def used_last_minute(self) -> int:
        with self._lock:
            now = time.time()
            return sum(1 for t in self._calls if now - t <= 60)


@dataclass
class PlayerDebug:
    position: str
    action: HockeyAction = field(default_factory=lambda: GLIDE_ACTION)
    situation: str = ""
    result: str = ""
    fallback: bool = False
    memory: str = ""
    coach_instruction: str = ""


@dataclass
class TeamSettings:
    team: str = "Red"
    name_prefix: str = "Bot"
    cycle_delay: float = float(os.getenv("TEAM_CYCLE_SECONDS", "3.0"))
    coach_interval: float = float(os.getenv("COACH_INTERVAL", "10"))
    rpm_limit: int = int(os.getenv("RPM_LIMIT", "40"))
    llm_timeout: float = 20.0
    positions: tuple = POSITIONS
    stop_on_final: bool = False   # stop calling the LLM once the game is over (saves quota)


class TeamOrchestrator:
    def __init__(self, client: RinkClient, chain, coach: Coach, settings: TeamSettings,
                 limiter: Optional[RateLimiter] = None, uses_llm: bool = True) -> None:
        self.client = client
        self.chain = chain
        self.coach = coach
        self.s = settings
        self.uses_llm = uses_llm
        self.limiter = limiter or RateLimiter(settings.rpm_limit)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

        self.latest_state: dict = {}
        self.events: list[dict] = []
        self._last_event_idx = 0
        self.plan: Optional[CoachPlan] = None
        self.plan_time = 0.0
        self.coach_history: deque[CoachResult] = deque(maxlen=10)
        self.coach_note = ""
        self.overrides = {p: "" for p in settings.positions}
        self.debug = {p: PlayerDebug(p) for p in settings.positions}
        self.histories = {p: ChatHistory(3) for p in settings.positions}
        self.memories = {p: EpisodicMemory() for p in settings.positions}
        self.cycles = 0
        self.last_batch_latency = 0.0
        self.status = "stopped"
        self._threads: list[threading.Thread] = []
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self.stop_event.clear()
        self.status = "running"
        self._threads = [
            threading.Thread(target=self._players_loop, daemon=True, name=f"{self.s.team}-players"),
            threading.Thread(target=self._coach_loop, daemon=True, name=f"{self.s.team}-coach"),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self.stop_event.set()
        for t in self._threads:
            t.join(timeout=3)
        self.status = "stopped"

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def agent_name(self, position: str) -> str:
        return f"{self.s.team}{self.s.name_prefix}" if self.s.name_prefix else ""

    # -------------------------------------------------------------- helpers
    def _refresh(self) -> Optional[dict]:
        try:
            state = self.client.get_state()
        except Exception as e:
            self.status = f"rink unreachable: {type(e).__name__}"
            return None
        self.status = "running"
        if state.get("event_count", 0) < self._last_event_idx:  # new game started
            self.events, self._last_event_idx = [], 0
        try:
            new = self.client.get_events(self._last_event_idx)
            if new:
                self.events.extend(new)
                self.events = self.events[-400:]
                self._last_event_idx = new[-1]["idx"]
        except Exception:
            pass
        with self.lock:
            self.latest_state = state
        return state

    def coach_instruction(self, position: str) -> str:
        if self.plan is None or time.time() - self.plan_time > 3 * self.s.coach_interval + 30:
            return ""
        txt = self.plan.for_position(position)
        return f"[{self.plan.tactic}] {txt}" if txt else ""

    # --------------------------------------------------------------- players
    def _players_loop(self) -> None:
        while not self.stop_event.is_set():
            started = time.time()
            state = self._refresh()
            if state is not None and self.s.stop_on_final and state.get("match_state") == "Final":
                self.status = "game over - team stopped"
                self.stop_event.set()
                break
            if state is not None:
                self.players_step(state)
            self.stop_event.wait(max(0.1, self.s.cycle_delay - (time.time() - started)))

    def players_step(self, state: dict) -> None:
        self.cycles += 1
        team, positions = self.s.team, self.s.positions
        reports = {p: analyze(state, team, p) for p in positions}

        if state.get("match_state") in NON_PLAYING:
            for p in positions:
                act = rule_based_action(reports[p]) if state.get("match_state") == "Waiting" else GLIDE_ACTION
                act = act.model_copy(update={"action": "skate", "pass_to": None, "reasoning": "no live play - no LLM call"})
                self._send(p, act, reports[p], fallback=False)
            return

        inputs = []
        for p in positions:
            self.memories[p].reflect(reports[p], state)
            inputs.append({
                "state": state, "team": team, "position": p, "name": self.agent_name(p),
                "override": self.overrides.get(p, "") or self.coach_note,
                "coach_instruction": self.coach_instruction(p),
                "memory": self.memories[p].summary(),
                "history": self.histories[p].messages(),
            })

        if self.uses_llm and not self.limiter.acquire(len(inputs), self.stop_event):
            return
        t0 = time.time()
        try:
            fut = self._pool.submit(self.chain.batch, inputs, {"max_concurrency": len(inputs)})
            outs = fut.result(timeout=self.s.llm_timeout)
        except Exception as e:
            log.warning("batch failed: %s", e)
            outs = [{"action": rule_based_action(reports[p]), "fallback": True} for p in positions]
        self.last_batch_latency = time.time() - t0

        for p, out in zip(positions, outs):
            act: HockeyAction = out["action"]
            self._send(p, act, reports[p], fallback=bool(out.get("fallback")), situation=out.get("situation", ""))
            self.memories[p].record(self.cycles, reports[p], state, act.short())
            self.histories[p].add(compact_turn(state, reports[p]), json.dumps(act.model_dump(exclude={"reasoning"})))

    def _send(self, position: str, act: HockeyAction, report: dict, fallback: bool, situation: str = "") -> None:
        try:
            result = self.client.send_action(self.s.team, position, act, self.agent_name(position)).get("result", "")
        except Exception as e:
            result = f"failed: {type(e).__name__}"
        d = self.debug[position]
        d.action, d.result, d.fallback = act, result, fallback
        d.situation = situation or d.situation
        d.memory = self.memories[position].summary()
        d.coach_instruction = self.coach_instruction(position)

    # ----------------------------------------------------------------- coach
    def _coach_loop(self) -> None:
        # first plan shortly after the puck drops
        self.stop_event.wait(2.0)
        while not self.stop_event.is_set():
            state = self.latest_state
            if state.get("match_state") == "Playing":
                if not self.coach.mock and not self.limiter.acquire(3, self.stop_event):
                    break
                result = self.coach.think(self.coach_note)
                self.plan, self.plan_time = result.plan, time.time()
                self.coach_history.appendleft(result)
            self.stop_event.wait(self.s.coach_interval)
