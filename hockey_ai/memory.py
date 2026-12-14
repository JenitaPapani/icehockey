"""Memory -- Lesson [30-35] "The challenge of statelessness".

LLMs remember nothing between calls. We *simulate* memory two ways:

* ``ChatHistory``  -- the last few Human/AI turns are re-sent every call
  (User input -> append -> send full array -> LLM output -> append).
* ``EpisodicMemory`` -- a ring buffer of (situation, action, outcome) with a
  tiny reflection score, summarised into one line so the prompt stays short.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class ChatHistory:
    """Rolling window of the last ``max_turns`` Human/AI exchanges."""

    def __init__(self, max_turns: int = 3) -> None:
        self.max_turns = max_turns
        self._turns: deque[tuple[str, str]] = deque(maxlen=max_turns)

    def add(self, human: str, ai: str) -> None:
        self._turns.append((human, ai))

    def messages(self) -> list[BaseMessage]:
        out: list[BaseMessage] = []
        for human, ai in self._turns:
            out.append(HumanMessage(content=human))
            out.append(AIMessage(content=ai))
        return out

    def clear(self) -> None:
        self._turns.clear()

    def __len__(self) -> int:
        return len(self._turns)


@dataclass
class Episode:
    cycle: int
    puck_status: str
    action: str
    dist_to_puck: float
    score_for: int
    score_against: int
    had_puck: bool
    effectiveness: Optional[float] = None
    note: str = ""


class EpisodicMemory:
    """Ring buffer of episodes + a simple reflection step."""

    def __init__(self, max_size: int = 100) -> None:
        self._buf: deque[Episode] = deque(maxlen=max_size)
        self.low_streak = 0

    def __len__(self) -> int:
        return len(self._buf)

    def record(self, cycle: int, report: dict, state: dict, action_short: str) -> None:
        score = state.get("score", {})
        team = report["team"]
        opp = "Blue" if team == "Red" else "Red"
        self._buf.append(Episode(
            cycle=cycle,
            puck_status=report["puck_status"],
            action=action_short,
            dist_to_puck=report["dist_to_puck"],
            score_for=score.get(team, 0),
            score_against=score.get(opp, 0),
            had_puck=report["puck_status"] == "you",
        ))

    def reflect(self, report: dict, state: dict) -> Optional[float]:
        """Score the previous action now that we can see its outcome (0..1)."""
        if not self._buf:
            return None
        prev = self._buf[-1]
        if prev.effectiveness is not None:
            return prev.effectiveness
        score = state.get("score", {})
        team = report["team"]
        opp = "Blue" if team == "Red" else "Red"
        s = 0.5
        if score.get(team, 0) > prev.score_for:
            s, prev.note = 1.0, "we scored"
        elif score.get(opp, 0) > prev.score_against:
            s, prev.note = 0.0, "they scored"
        elif report["puck_status"] in ("you", "teammate") and prev.puck_status in ("opponent", "loose"):
            s, prev.note = 0.9, "won the puck"
        elif prev.had_puck and report["puck_status"] == "opponent":
            s, prev.note = 0.1, "lost the puck"
        elif report["puck_status"] == "loose" and report["dist_to_puck"] < prev.dist_to_puck - 15:
            s, prev.note = 0.7, "closing on the puck"
        elif report["puck_status"] == "loose" and report["dist_to_puck"] > prev.dist_to_puck + 25:
            s, prev.note = 0.3, "drifting away from the puck"
        prev.effectiveness = s
        self.low_streak = self.low_streak + 1 if s < 0.35 else 0
        return s

    def summary(self, n: int = 4) -> str:
        """One compact line for the prompt (keeps the token budget small)."""
        recent = list(self._buf)[-n:]
        if not recent:
            return "none yet"
        parts = []
        for e in recent:
            tag = f" -> {e.note}" if e.note else ""
            parts.append(f"{e.action}{tag}")
        warn = " WARNING: last moves were not working, try something different." if self.low_streak >= 3 else ""
        return "; ".join(parts) + "." + warn
