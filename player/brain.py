"""Build the decision chain for a player from settings (NIM or mock)."""

from __future__ import annotations

from hockey_ai.chains import build_decision_chain
from hockey_ai.llm_factory import get_settings, make_chat_model


def make_player_chain(mock: bool | None = None, model: str | None = None,
                      structured_mode: str | None = None, few_shot: bool = True):
    s = get_settings()
    if mock is None:
        mock = s.mode == "mock"
    if mock:
        return build_decision_chain(mock=True)
    llm = make_chat_model(model or s.player_model, temperature=0.0, max_tokens=300)
    return build_decision_chain(llm, structured_mode or s.structured_mode, few_shot=few_shot)
