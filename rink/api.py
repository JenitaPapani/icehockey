"""REST API for The Rink.

Agents only need two endpoints:

    GET  /api/state    -> current snapshot (positions, puck, score, clock)
    POST /api/action   -> skate_to point (or skate vector) + optional shoot / pass / check

Extra endpoints: play-by-play events, match control for headless servers,
a live scoreboard and a browser viewer (see ``rink/web.py``).
"""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rink import web
from rink.config import CONFIG
from rink.state import StateManager

# Set by rink/main.py (or by tests) before the app serves requests
state_manager: StateManager = None  # type: ignore

app = FastAPI(title="The Rink", description="Agentic Ice Hockey game server")
app.include_router(web.router)


class SkateVector(BaseModel):
    dx: float = 0.0
    dy: float = 0.0


class Point(BaseModel):
    x: float
    y: float


class ActionRequest(BaseModel):
    team: str
    position: str
    skate_to: Optional[Point] = None          # preferred: skate to this point and stop
    skate: SkateVector = Field(default_factory=SkateVector)  # alternative: hold a direction
    action: Literal["skate", "shoot", "pass", "check"] = "skate"
    pass_to: Optional[str] = None
    shot_target: Literal["top", "middle", "bottom"] = "middle"
    power: float = 0.8
    agent_name: Optional[str] = ""


def _busy() -> JSONResponse:
    return JSONResponse(status_code=503, content={"error": "Server busy, try again"})


@app.get("/api/state")
def get_state() -> JSONResponse:
    try:
        return JSONResponse(content=state_manager.read_snapshot())
    except TimeoutError:
        return _busy()


@app.get("/api/rink")
def get_rink() -> dict:
    """Static geometry so agents do not have to hard-code the rink."""
    return {
        "width": CONFIG.WIDTH,
        "height": CONFIG.HEIGHT,
        "goal_lines": {"Red_defends": CONFIG.GOAL_LINE_LEFT, "Blue_defends": CONFIG.GOAL_LINE_RIGHT},
        "blue_lines": [CONFIG.BLUE_LINE_LEFT, CONFIG.BLUE_LINE_RIGHT],
        "net_mouth_y": [CONFIG.CENTER_Y - CONFIG.NET_HALF_WIDTH, CONFIG.CENTER_Y + CONFIG.NET_HALF_WIDTH],
        "positions": list(CONFIG.POSITIONS),
        "teams": list(CONFIG.TEAMS),
        "period_length": CONFIG.PERIOD_LENGTH,
        "periods": CONFIG.PERIODS,
    }


@app.post("/api/action")
def post_action(action: ActionRequest) -> JSONResponse:
    if action.team not in CONFIG.TEAMS:
        return JSONResponse(status_code=400, content={"error": "team must be 'Red' or 'Blue'"})
    if action.position not in CONFIG.POSITIONS:
        return JSONResponse(
            status_code=400,
            content={"error": f"position must be one of {list(CONFIG.POSITIONS)}"},
        )
    if not state_manager.acquire():
        return _busy()
    try:
        result = state_manager.apply_action(
            team=action.team,
            position=action.position,
            skate=action.skate.model_dump(),
            skate_to=action.skate_to.model_dump() if action.skate_to else None,
            action=action.action,
            pass_to=action.pass_to,
            shot_target=action.shot_target,
            power=action.power,
            agent_name=action.agent_name or "",
        )
        return JSONResponse(content=result)
    finally:
        state_manager.release()


@app.get("/api/events")
def get_events(since: int = Query(0, ge=0)) -> JSONResponse:
    """Play-by-play log. Pass ``since`` = last idx you saw to get only new events."""
    try:
        return JSONResponse(content={"events": state_manager.events_since(since)})
    except TimeoutError:
        return _busy()


@app.post("/api/control/start")
def control_start() -> dict:
    """Same as pressing SPACE in the rink window (start / resume / new game)."""
    if not state_manager.acquire():
        return {"started": False, "error": "busy"}
    try:
        started = state_manager.start_game()
        return {"started": started, "phase": state_manager.state.phase.value}
    finally:
        state_manager.release()


@app.post("/api/control/new_game")
def control_new_game() -> dict:
    if not state_manager.acquire():
        return {"ok": False, "error": "busy"}
    try:
        state_manager.new_game()
        return {"ok": True, "phase": state_manager.state.phase.value}
    finally:
        state_manager.release()


@app.get("/api/scoreboard")
def get_scoreboard() -> JSONResponse:
    if not state_manager.acquire():
        return _busy()
    try:
        summary = state_manager.export_summary()
        summary.pop("events", None)
        summary["period"] = state_manager.state.period
        summary["clock"] = round(state_manager.state.clock, 1)
        return JSONResponse(content=summary)
    finally:
        state_manager.release()


@app.get("/api/game_summary")
def get_game_summary(previous: bool = False) -> JSONResponse:
    """Full box score + play-by-play (input for the post-game analysis pipeline)."""
    if previous and state_manager.previous_game:
        return JSONResponse(content=state_manager.previous_game)
    if not state_manager.acquire():
        return _busy()
    try:
        return JSONResponse(content=state_manager.export_summary())
    finally:
        state_manager.release()
