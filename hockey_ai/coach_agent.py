"""The Coach: a ReAct agent -- Lesson [50-52] The Blueprint of Autonomy.

    User request -> Agent node (Thought) -> Tools node (Action) -> Observation
                 -> ... loop ... -> final AIMessage

Two implementations of the same idea:

* ``create_react_agent`` from LangGraph: a stateful, cyclical graph.
* ``run_tool_loop``: the same loop written by hand with ``llm.bind_tools``,
  so you can see that the model only *asks* for tools and we execute them.

The agent's free-text analysis is then piped into a second chain that
returns a validated ``CoachPlan`` -- a chain of chains.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from hockey_ai import prompts
from hockey_ai.coach_tools import make_coach_tools
from hockey_ai.mock_brain import mock_coach_plan
from hockey_ai.schemas import CoachPlan


def create_coach_graph(llm, tools: list, team: str):
    """LangGraph ReAct agent with the coach persona as its governing system message.

    The course notebooks use ``create_react_agent(..., state_modifier=...)``.
    Newer LangGraph renamed the argument to ``prompt`` and, from LangGraph 1.0,
    points to ``langchain.agents.create_agent`` as the successor; the prebuilt
    function still works, so we keep the course's version.
    """
    import warnings

    from langgraph.prebuilt import create_react_agent

    system = prompts.COACH_SYSTEM.format(team=team)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return create_react_agent(llm, tools, prompt=system)
        except TypeError:  # older LangGraph releases (as used in the course notebooks)
            return create_react_agent(llm, tools, state_modifier=system)


def run_tool_loop(llm, tools: list, messages: list[BaseMessage], max_steps: int = 5) -> list[BaseMessage]:
    """Hand-written ReAct loop (what the graph does for you)."""
    by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    for _ in range(max_steps):
        ai: AIMessage = llm_with_tools.invoke(messages)
        messages.append(ai)
        if not getattr(ai, "tool_calls", None):
            break
        for call in ai.tool_calls:
            fn = by_name.get(call["name"])
            try:
                result = fn.invoke(call.get("args", {})) if fn else f"Unknown tool {call['name']}"
            except Exception as e:  # report the error back so the agent can self-correct
                result = f"Tool error: {e}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"]))
    return messages


def summarize_trace(messages: list[BaseMessage]) -> tuple[str, list[dict]]:
    """Final answer text + the tool calls made along the way."""
    calls: list[dict] = []
    final = ""
    for m in messages:
        if isinstance(m, AIMessage):
            for c in getattr(m, "tool_calls", None) or []:
                calls.append({"tool": c["name"], "args": c.get("args", {})})
            if m.content and not getattr(m, "tool_calls", None):
                final = m.content if isinstance(m.content, str) else str(m.content)
    return final, calls


@dataclass
class CoachResult:
    plan: CoachPlan
    analysis: str
    tool_calls: list = field(default_factory=list)
    latency: float = 0.0
    error: str = ""


class Coach:
    """Owns the toolbox, the ReAct agent and the plan-structuring chain."""

    def __init__(
        self,
        team: str,
        state_provider: Callable[[], dict],
        events_provider: Callable[[], list],
        llm=None,
        use_langgraph: bool = True,
        mock: bool = False,
    ) -> None:
        self.team = team
        self.state_provider = state_provider
        self.events_provider = events_provider
        self.mock = mock or llm is None
        self.llm = llm
        self.tools = make_coach_tools(team, state_provider, events_provider)
        self.graph = None
        if not self.mock and use_langgraph:
            try:
                self.graph = create_coach_graph(llm, self.tools, team)
            except Exception:
                self.graph = None  # fall back to the hand-written loop
        if not self.mock:
            # chain of chains: free-text analysis -> structured CoachPlan
            self.plan_chain = prompts.COACH_TO_PLAN_PROMPT | llm.with_structured_output(CoachPlan)

    # -- agent ----------------------------------------------------------------
    def _run_agent(self, request: str) -> list[BaseMessage]:
        if self.graph is not None:
            out = self.graph.invoke({"messages": [HumanMessage(content=request)]}, {"recursion_limit": 12})
            return out["messages"]
        system = SystemMessage(content=prompts.COACH_SYSTEM.format(team=self.team))
        return run_tool_loop(self.llm, self.tools, [system, HumanMessage(content=request)])

    def ask(self, question: str) -> tuple[str, list[dict]]:
        """Free-form question for the coach (e.g. 'Who is their most dangerous shooter?')."""
        if self.mock:
            return "[mock coach] I need a real model to answer questions.", []
        return summarize_trace(self._run_agent(question))

    def think(self, human_note: str = "") -> CoachResult:
        """One coaching cycle: ReAct analysis -> structured plan."""
        t0 = time.time()
        if self.mock:
            plan = mock_coach_plan(self.state_provider() or {}, self.team)
            return CoachResult(plan=plan, analysis=plan.assessment, latency=time.time() - t0)
        note = f"Note from the human head coach: {human_note.strip()[:500]}" if human_note.strip() else ""
        request = prompts.COACH_REQUEST.format(team=self.team, human_note=note)
        try:
            analysis, calls = summarize_trace(self._run_agent(request))
            plan: Optional[CoachPlan] = self.plan_chain.invoke({"analysis": analysis or request})
            if plan is None:
                raise ValueError("coach plan could not be structured")
            return CoachResult(plan=plan, analysis=analysis, tool_calls=calls, latency=time.time() - t0)
        except Exception as e:
            plan = mock_coach_plan(self.state_provider() or {}, self.team)
            plan.assessment = f"[fallback plan - coach LLM error: {type(e).__name__}] " + plan.assessment
            return CoachResult(plan=plan, analysis="", latency=time.time() - t0, error=str(e))
