"""Look -> Think -> Act -> Reflect loop for ONE hockey agent.

    Look     GET /api/state
    Reflect  score the previous action from what happened (episodic memory)
    Think    one LLM call through the LCEL decision chain (structured HockeyAction)
    Act      POST /api/action
    Remember append a compact Human/AI turn to the chat history

Any failure (server down, LLM timeout, bad JSON) never stops the loop: the
chain falls back to the rule-based hint, and the loop to a safe glide.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from hockey_ai.memory import ChatHistory, EpisodicMemory
from hockey_ai.mock_brain import rule_based_action
from hockey_ai.rink_client import RinkClient
from hockey_ai.rink_math import analyze, format_situation
from hockey_ai.schemas import GLIDE_ACTION, HockeyAction

log = logging.getLogger("hockey.player")

NON_PLAYING = ("Waiting", "Intermission", "Final", "Goal")


@dataclass
class IterationResult:
    cycle: int
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    state: Optional[dict] = None
    situation: str = ""
    action: HockeyAction = field(default_factory=lambda: GLIDE_ACTION)
    used_llm: bool = False
    latency: float = 0.0
    fallback_reason: str = ""
    server_result: str = ""
    memory: str = ""


def compact_turn(state: dict, report: dict) -> str:
    """Short 'human' line stored in chat history (keeps prompts small)."""
    clock = float(state.get("clock", 0) or 0)
    return (f"P{state.get('period')} {int(clock // 60)}:{int(clock % 60):02d} | puck: {report['puck_status']} "
            f"| me ({report['me']['x']:.0f},{report['me']['y']:.0f}) | net {report['dist_to_target_net']:.0f}px")


class AgentLoop:
    def __init__(
        self,
        client: RinkClient,
        chain,
        team: str,
        position: str,
        agent_name: str = "",
        get_persona: Callable[[], str] = lambda: "",
        get_override: Callable[[], str] = lambda: "",
        get_coach_instruction: Callable[[], str] = lambda: "",
        on_iteration: Callable[[IterationResult], None] = lambda r: None,
        stop_event: Optional[threading.Event] = None,
        cycle_delay: float = 1.5,
        llm_timeout: float = 12.0,
        history_turns: int = 3,
    ) -> None:
        if team not in ("Red", "Blue"):
            raise ValueError("team must be Red or Blue")
        self.client = client
        self.chain = chain
        self.team = team
        self.position = position
        self.agent_name = agent_name
        self.get_persona = get_persona
        self.get_override = get_override
        self.get_coach_instruction = get_coach_instruction
        self.on_iteration = on_iteration
        self.stop_event = stop_event or threading.Event()
        self.cycle_delay = cycle_delay
        self.llm_timeout = llm_timeout
        self.history = ChatHistory(max_turns=history_turns)
        self.memory = EpisodicMemory()
        self.cycle = 0
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    # ------------------------------------------------------------------
    def run(self) -> None:
        log.info("agent loop started: %s %s", self.team, self.position)
        while not self.stop_event.is_set():
            started = time.time()
            result = self.step()
            try:
                self.on_iteration(result)
            except Exception:
                pass
            # keep a steady rhythm: subtract the time the LLM already took
            self.stop_event.wait(max(0.1, self.cycle_delay - (time.time() - started)))
        log.info("agent loop stopped")

    def step(self) -> IterationResult:
        self.cycle += 1
        res = IterationResult(cycle=self.cycle)

        # --- Look --------------------------------------------------------
        try:
            state = self.client.get_state()
        except Exception as e:
            res.fallback_reason = f"server unreachable: {type(e).__name__}"
            return res
        res.state = state
        report = analyze(state, self.team, self.position)
        res.situation = format_situation(report, state)

        # Outside live play: spawn / warm up without spending an LLM call
        if state.get("match_state") in NON_PLAYING:
            if state.get("match_state") == "Waiting":
                action = rule_based_action(report).model_copy(
                    update={"action": "skate", "pass_to": None, "reasoning": "pre-game warm-up (no LLM call)"})
            else:
                action = GLIDE_ACTION.model_copy(
                    update={"reasoning": f"{state.get('match_state')}: no live play, no LLM call"})
            res.action = action
            res.server_result = self._act(action)
            return res

        # --- Reflect on the previous move ------------------------------------
        self.memory.reflect(report, state)
        res.memory = self.memory.summary()

        # --- Think -------------------------------------------------------------
        inputs = {
            "state": state,
            "team": self.team,
            "position": self.position,
            "name": self.agent_name,
            "persona": self.get_persona(),
            "override": self.get_override(),
            "coach_instruction": self.get_coach_instruction(),
            "memory": res.memory,
            "history": self.history.messages(),
        }
        t0 = time.time()
        try:
            future = self._pool.submit(self.chain.invoke, inputs)
            out = future.result(timeout=self.llm_timeout)
            action: HockeyAction = out["action"]
            res.used_llm = not out.get("fallback", False)
            if out.get("fallback"):
                res.fallback_reason = "LLM error - used rule-based hint"
        except concurrent.futures.TimeoutError:
            action = GLIDE_ACTION
            res.fallback_reason = f"LLM timeout after {self.llm_timeout:.0f}s - gliding"
        except Exception as e:
            action = GLIDE_ACTION
            res.fallback_reason = f"chain error: {type(e).__name__}: {e}"[:200]
        res.latency = time.time() - t0
        res.action = action

        # --- Act ----------------------------------------------------------------
        res.server_result = self._act(action)

        # --- Remember -------------------------------------------------------------
        self.memory.record(self.cycle, report, state, action.short())
        self.history.add(compact_turn(state, report),
                         json.dumps(action.model_dump(exclude={"reasoning"})))
        return res

    def _act(self, action: HockeyAction) -> str:
        try:
            out = self.client.send_action(self.team, self.position, action, self.agent_name)
            return out.get("result", "ok")
        except Exception as e:
            return f"action failed: {type(e).__name__}"
