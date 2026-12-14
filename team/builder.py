"""Wire a TeamOrchestrator from settings (NIM or mock)."""

from __future__ import annotations

from hockey_ai.chains import build_decision_chain
from hockey_ai.coach_agent import Coach
from hockey_ai.llm_factory import get_settings, make_chat_model
from hockey_ai.rink_client import RinkClient
from team.orchestrator import RateLimiter, TeamOrchestrator, TeamSettings


def build_team(server: str = "localhost", port: int = 8000, team: str = "Red", mock: bool | None = None,
               player_model: str | None = None, coach_model: str | None = None,
               structured_mode: str | None = None, settings: TeamSettings | None = None,
               use_langgraph: bool = True, api_key: str | None = None) -> TeamOrchestrator:
    s = get_settings()
    if mock is None:
        mock = s.mode == "mock"
    ts = settings or TeamSettings(team=team)
    ts.team = team
    client = RinkClient(server, port)
    holder: dict = {}

    def state_provider() -> dict:
        orch = holder.get("orch")
        return orch.latest_state if orch else {}

    def events_provider() -> list:
        orch = holder.get("orch")
        return orch.events if orch else []

    if mock:
        chain = build_decision_chain(mock=True)
        coach = Coach(team, state_provider, events_provider, llm=None, mock=True)
    else:
        player_llm = make_chat_model(player_model or s.player_model, temperature=0.0, max_tokens=300, api_key=api_key)
        coach_llm = make_chat_model(coach_model or s.coach_model, temperature=0.2, max_tokens=700, api_key=api_key)
        chain = build_decision_chain(player_llm, structured_mode or s.structured_mode)
        coach = Coach(team, state_provider, events_provider, llm=coach_llm, use_langgraph=use_langgraph)

    orch = TeamOrchestrator(client, chain, coach, ts, RateLimiter(ts.rpm_limit), uses_llm=not mock)
    holder["orch"] = orch
    return orch
