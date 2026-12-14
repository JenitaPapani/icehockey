"""Pydantic schemas -- Lesson [40-43] Mastering Structured Output.

"The class structure itself dictates exactly how the LLM interprets, formats
and generates the data." Every field description below is sent to the model,
either by ``llm.with_structured_output(Model)`` (native, preferred) or by
``JsonOutputParser(pydantic_object=Model).get_format_instructions()``.

Small models occasionally return 1.3 for a value that must be <= 1, or
"Pass" instead of "pass". Instead of crashing the agent we *clamp and
normalise* in ``field_validator``s -- runtime validation is what makes the
output type-safe.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

Position = Literal["Goalie", "Defense", "Center", "Wing"]
POSITIONS: tuple[str, ...] = ("Goalie", "Defense", "Center", "Wing")
TEAMS: tuple[str, ...] = ("Red", "Blue")


def _clamp(v, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN
        return default
    return max(lo, min(hi, f))


# ---------------------------------------------------------------------------
# 1. The per-player decision (generation)
# ---------------------------------------------------------------------------
class HockeyAction(BaseModel):
    """One decision for one hockey player for the next ~2 seconds of play."""

    # `reasoning` comes FIRST on purpose: the model writes its chain of thought
    # before it commits to numbers (Lesson 30-35, Chain-of-Thought).
    reasoning: str = Field(
        default="",
        description="Think step by step in at most 25 words: who has the puck, where you are, what you will do and why.",
    )
    skate_to_x: Optional[float] = Field(
        default=None,
        description="x coordinate (0-1200) of the point to skate to. Copy it from the situation report.",
    )
    skate_to_y: Optional[float] = Field(
        default=None,
        description="y coordinate (0-600) of the point to skate to. Copy it from the situation report.",
    )
    action: Literal["skate", "shoot", "pass", "check"] = Field(
        default="skate",
        description="skate = just move; shoot = shoot at the opponent net (only if YOU carry the puck); "
        "pass = pass to a teammate (only if YOU carry the puck); check = body-check the opponent puck carrier if within 34px.",
    )
    pass_to: Optional[Position] = Field(
        default=None, description="Teammate position to pass to. Required when action is 'pass', otherwise null."
    )
    shot_target: Literal["top", "middle", "bottom"] = Field(
        default="middle", description="Where to aim inside the net when shooting (top/bottom of the screen, or middle)."
    )
    power: float = Field(default=0.8, description="Shot power from 0 (soft) to 1 (slapshot).")

    @field_validator("skate_to_x", mode="before")
    @classmethod
    def _clamp_x(cls, v):
        return None if v in (None, "", "null") else _clamp(v, 0.0, 1200.0, default=600.0)

    @field_validator("skate_to_y", mode="before")
    @classmethod
    def _clamp_y(cls, v):
        return None if v in (None, "", "null") else _clamp(v, 0.0, 600.0, default=300.0)

    @field_validator("power", mode="before")
    @classmethod
    def _clamp_power(cls, v):
        return _clamp(v, 0.0, 1.0, default=0.8)

    @field_validator("action", mode="before")
    @classmethod
    def _norm_action(cls, v):
        v = str(v or "skate").strip().lower()
        aliases = {"move": "skate", "shot": "shoot", "hit": "check", "slapshot": "shoot", "none": "skate"}
        v = aliases.get(v, v)
        return v if v in ("skate", "shoot", "pass", "check") else "skate"

    @field_validator("pass_to", mode="before")
    @classmethod
    def _norm_pass_to(cls, v):
        if v in (None, "", "null", "None"):
            return None
        v = str(v).strip().title()
        aliases = {"Goalkeeper": "Goalie", "Defence": "Defense", "Defenseman": "Defense",
                   "Centre": "Center", "Winger": "Wing", "Forward": "Wing"}
        v = aliases.get(v, v)
        return v if v in POSITIONS else None

    @field_validator("shot_target", mode="before")
    @classmethod
    def _norm_target(cls, v):
        v = str(v or "middle").strip().lower()
        return v if v in ("top", "middle", "bottom") else "middle"

    @model_validator(mode="after")
    def _consistent(self):
        if self.action == "pass" and self.pass_to is None:
            self.action = "skate"
        if self.action != "pass":
            self.pass_to = None
        return self

    def to_api_payload(self, team: str, position: str, agent_name: str = "") -> dict:
        """Translate the LLM decision into the rink's POST /api/action body."""
        has_target = self.skate_to_x is not None and self.skate_to_y is not None
        return {
            "team": team,
            "position": position,
            "skate_to": {"x": self.skate_to_x, "y": self.skate_to_y} if has_target else None,
            "skate": {"dx": 0.0, "dy": 0.0},  # no target = glide
            "action": self.action,
            "pass_to": self.pass_to,
            "shot_target": self.shot_target,
            "power": self.power,
            "agent_name": agent_name,
        }

    def short(self) -> str:
        extra = f"->{self.pass_to}" if self.action == "pass" else ""
        if self.skate_to_x is None or self.skate_to_y is None:
            return f"{self.action}{extra} (glide)"
        return f"{self.action}{extra} to ({self.skate_to_x:.0f},{self.skate_to_y:.0f})"


GLIDE_ACTION = HockeyAction(reasoning="fallback: keep gliding safely", action="skate")


# ---------------------------------------------------------------------------
# 2. The coach's plan (nested schema, List[...] of sub-models)
# ---------------------------------------------------------------------------
class PlayerInstruction(BaseModel):
    """A tactical instruction for one player."""

    position: Position = Field(description="Which player this instruction is for.")
    instruction: str = Field(description="One concrete, actionable sentence (max 20 words).")

    @field_validator("position", mode="before")
    @classmethod
    def _norm_pos(cls, v):
        return HockeyAction._norm_pass_to(v) or "Center"


class CoachPlan(BaseModel):
    """The coach's game plan for the next shift."""

    assessment: str = Field(description="Two sentences: what is happening in the game and why.")
    tactic: Literal["aggressive_forecheck", "balanced", "neutral_zone_trap", "protect_lead", "all_out_attack"] = Field(
        description="Overall team tactic for the next shift."
    )
    instructions: List[PlayerInstruction] = Field(description="Exactly one instruction per position: Goalie, Defense, Center, Wing.")

    @field_validator("tactic", mode="before")
    @classmethod
    def _norm_tactic(cls, v):
        v = str(v or "balanced").strip().lower().replace(" ", "_").replace("-", "_")
        allowed = ("aggressive_forecheck", "balanced", "neutral_zone_trap", "protect_lead", "all_out_attack")
        return v if v in allowed else "balanced"

    def for_position(self, position: str) -> str:
        for ins in self.instructions:
            if ins.position == position:
                return ins.instruction
        return ""


# ---------------------------------------------------------------------------
# 3. Document tagging / extraction (notebook 3 of the structured-output lesson)
# ---------------------------------------------------------------------------
EventType = Literal["goal", "shot", "save", "turnover", "check", "block", "penalty", "pass", "other"]
ShotLocation = Literal["slot", "left_circle", "right_circle", "point", "behind_net", "long_range", "none"]


class TaggedEvent(BaseModel):
    """One hockey event found in a piece of commentary."""

    event_type: EventType = Field(description="What happened.")
    team: Optional[Literal["Red", "Blue"]] = Field(default=None, description="Team of the player who performed the event.")
    player: Optional[str] = Field(default=None, description="Player nickname exactly as written, e.g. 'Frosty'.")
    shot_location: ShotLocation = Field(default="none", description="Where a shot/goal came from, else 'none'.")


class MatchTags(BaseModel):
    """All events mentioned in a commentary passage (List[...] turns generation into extraction)."""

    events: List[TaggedEvent] = Field(default_factory=list, description="Every distinct event, in order.")


# ---------------------------------------------------------------------------
# 4. Phase-1 schema of the Intelligence Pipeline (lesson 61-62 assessment)
# ---------------------------------------------------------------------------
class ReportAnalysis(BaseModel):
    """Structured reading of ONE scout report about ONE incident."""

    sentiment: Literal["positive", "negative", "neutral"] = Field(
        description="How the report judges the play of the player at fault/credited."
    )
    event_type: EventType = Field(description="The main event the report describes.")
    player: str = Field(description="Nickname of the player responsible for the main event (e.g. the one who gave the puck away).")
    team: Literal["Red", "Blue"] = Field(description="Team of that player.")
    shot_location: ShotLocation = Field(
        default="none", description="If the main event is a goal or shot: where it was taken from. Otherwise 'none'."
    )
