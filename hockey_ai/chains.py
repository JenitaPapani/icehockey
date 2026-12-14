"""LCEL pipelines -- Lesson [20-24] Mastering LCEL Orchestration.

The player's brain is one declarative pipeline:

    RunnableParallel(report=analyze, persona=..., passthrough)      # parallel prep
      | RunnableLambda(to_prompt_vars)                                # custom Python logic
      | RunnablePassthrough.assign(action = prompt | llm_structured)  # the LLM step
      .with_fallbacks([rule_based])                                   # never crash the game

Because it is a Runnable it gets ``.invoke`` (one player), ``.batch``
(the whole team in parallel) and ``.stream`` for free.
"""

from __future__ import annotations

from operator import itemgetter
from typing import Iterable, Iterator, Optional

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import (
    Runnable,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from hockey_ai import prompts
from hockey_ai.mock_brain import rule_based_action
from hockey_ai.rink_math import analyze, format_situation
from hockey_ai.schemas import GLIDE_ACTION, HockeyAction


# ---------------------------------------------------------------- prep steps
def _analyze(x: dict) -> dict:
    return analyze(x["state"], x["team"], x["position"])


def _persona(x: dict) -> str:
    custom = (x.get("persona") or "").strip()
    return custom or prompts.persona_for(x["team"], x["position"], x.get("name", ""))


def _to_prompt_vars(x: dict) -> dict:
    """Merge the parallel branches into the variables the prompt expects."""
    inp, report = x["inp"], x["report"]
    override = (inp.get("override") or "").strip()[:500] or "none"
    return {
        "team": inp["team"],
        "position": inp["position"],
        "state": inp["state"],
        "report": report,
        "persona": x["persona"],
        "situation": format_situation(report, inp["state"]),
        "memory": inp.get("memory") or "none yet",
        "coach_instruction": inp.get("coach_instruction") or "no instruction yet - play your role",
        "override": override,
        "history": inp.get("history") or [],
    }


def build_context_chain() -> Runnable:
    """Independent prep tasks run side by side (dictionary == RunnableParallel)."""
    return RunnableParallel(
        report=RunnableLambda(_analyze),
        persona=RunnableLambda(_persona),
        inp=RunnablePassthrough(),
    ) | RunnableLambda(_to_prompt_vars)


# ---------------------------------------------------------------- LLM step
def _require_action(result) -> HockeyAction:
    if result is None:
        raise ValueError("model returned no structured output")
    if isinstance(result, dict):
        return HockeyAction.model_validate(result)
    return result


def build_decider(llm, structured_mode: str = "native", few_shot: bool = True) -> Runnable:
    """prompt | llm | parser  ->  HockeyAction.

    native : ``llm.with_structured_output(HockeyAction)`` - schema enforced by the NIM.
    parser : ``JsonOutputParser(pydantic_object=HockeyAction)`` - format instructions are
             injected into the system prompt, then the JSON is validated by Pydantic.
    """
    prompt = prompts.build_player_prompt(few_shot=few_shot)
    if structured_mode == "parser":
        parser = JsonOutputParser(pydantic_object=HockeyAction)
        prompt = prompt.partial(format_block="\n\nOUTPUT FORMAT:\n" + parser.get_format_instructions())
        return prompt | llm | parser | RunnableLambda(_require_action)
    prompt = prompt.partial(format_block="\n\nRespond with the structured decision only.")
    return prompt | llm.with_structured_output(HockeyAction) | RunnableLambda(_require_action)


def _fallback_action(x: dict) -> dict:
    act = rule_based_action(x["report"]) if x.get("report", {}).get("on_ice", True) else GLIDE_ACTION
    act = act.model_copy(update={"reasoning": "[fallback: LLM failed] " + act.reasoning.replace("[mock] ", "")})
    return {**x, "action": act, "fallback": True}


def build_decision_chain(llm=None, structured_mode: str = "native", few_shot: bool = True,
                         mock: bool = False) -> Runnable:
    """The full player pipeline. Input dict keys:

    state, team, position, [name, persona, coach_instruction, override, memory, history]

    Output: the prompt variables plus ``action`` (HockeyAction) and ``fallback`` (bool).
    """
    context = build_context_chain()
    if mock or llm is None:
        decide = RunnableLambda(lambda x: rule_based_action(x["report"]))
        return context | RunnablePassthrough.assign(action=decide, fallback=RunnableLambda(lambda _: False))
    decide = build_decider(llm, structured_mode, few_shot)
    main = context | RunnablePassthrough.assign(action=decide, fallback=RunnableLambda(lambda _: False))
    safe = context | RunnableLambda(_fallback_action)
    return main.with_fallbacks([safe])


def preview_messages(inputs: dict, structured_mode: str = "native", few_shot: bool = True) -> list:
    """The exact message list that would be sent (no LLM call) - handy for teaching/debugging."""
    vars_ = build_context_chain().invoke(inputs)
    prompt = prompts.build_player_prompt(few_shot=few_shot)
    if structured_mode == "parser":
        parser = JsonOutputParser(pydantic_object=HockeyAction)
        prompt = prompt.partial(format_block="\n\nOUTPUT FORMAT:\n" + parser.get_format_instructions())
    else:
        prompt = prompt.partial(format_block="\n\nRespond with the structured decision only.")
    return prompt.invoke(vars_).to_messages()


# ---------------------------------------------------------------- commentary
def build_commentary_chain(llm) -> Runnable:
    """prompt | llm | StrOutputParser -- use ``.stream`` for live typing in the UI."""
    return prompts.COMMENTARY_PROMPT | llm | StrOutputParser()


def commentary_inputs(state: dict, events: Iterable[dict], style: str = "excitable", sentences: int = 3) -> dict:
    clock = float(state.get("clock", 0) or 0)
    m, s = divmod(int(clock), 60)
    score = state.get("score", {})
    lines = [f"- {e.get('text', '')}" for e in list(events)[-8:]] or ["- (nothing yet)"]
    return {
        "style": style,
        "sentences": sentences,
        "score": f"Red {score.get('Red', 0)} - {score.get('Blue', 0)} Blue",
        "period": state.get("period", 1),
        "clock": f"{m}:{s:02d}",
        "events": "\n".join(lines),
    }


def stream_commentary(llm, state: dict, events: Iterable[dict], style: str = "excitable") -> Iterator[str]:
    chain = build_commentary_chain(llm)
    yield from chain.stream(commentary_inputs(state, events, style))


# ---------------------------------------------------------------- lesson helper
def build_scouting_chain(llm) -> Runnable:
    """Multi-variable template | llm | parser  (batch it over many players)."""
    return prompts.SCOUTING_TEMPLATE | llm | StrOutputParser()


def get(key: str) -> Runnable:
    """Tiny helper: ``itemgetter`` as a Runnable."""
    return RunnableLambda(itemgetter(key))


__all__ = [
    "build_context_chain",
    "build_decider",
    "build_decision_chain",
    "preview_messages",
    "build_commentary_chain",
    "commentary_inputs",
    "stream_commentary",
    "build_scouting_chain",
]
