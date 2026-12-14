"""Lesson [50-52] The Blueprint of Autonomy: Agents - with hockey.

LLM limitations -> @tool anatomy -> bind_tools ("the tool calling illusion")
-> hand-written ReAct loop -> LangGraph ReAct coach -> governing the agent
with a system message.

    python lessons/l5_agents.py [--dry-run]
"""

from _common import SAMPLE_EVENTS, SAMPLE_STATE, coach_llm, header, parse_args

from langchain_core.messages import HumanMessage, SystemMessage

from hockey_ai import prompts
from hockey_ai.coach_agent import Coach, run_tool_loop, summarize_trace
from hockey_ai.coach_tools import make_coach_tools

args = parse_args(__doc__)
tools = make_coach_tools("Red", lambda: SAMPLE_STATE, lambda: SAMPLE_EVENTS)
by_name = {t.name: t for t in tools}

# 1 ---------------------------------------------------------------------------
header("1. The limitation: language models cannot look at the rink or measure it")
q = "Exactly how many pixels is Red_Center from the Blue_net right now?"
print("Question:", q)
if not args.dry_run:
    print("Plain LLM ->", coach_llm().invoke(q).content.strip()[:200], "  (a guess - it cannot see the game)")

# 2 ---------------------------------------------------------------------------
header("2. Anatomy of a tool: decorator, docstring, type hints")
for t in tools:
    print(f"- {t.name}{list(t.args.keys())}: {t.description.splitlines()[0]}")
print("\nThe tool runs locally:", by_name["measure_distance"].invoke({"from_entity": "Red_Center", "to_entity": "Blue_net"}))

# 3 ---------------------------------------------------------------------------
header("3. The tool calling illusion: the model only REQUESTS a call")
if not args.dry_run:
    ai = coach_llm().bind_tools(tools).invoke(q)
    print("tool_calls requested by the model:", ai.tool_calls)
    for call in ai.tool_calls:
        print("executed here, locally ->", by_name[call["name"]].invoke(call["args"]))

# 4 ---------------------------------------------------------------------------
header("4. A hand-written ReAct loop (Thought -> Action -> Observation -> ...)")
if not args.dry_run:
    msgs = run_tool_loop(coach_llm(), tools, [
        SystemMessage(content=prompts.COACH_SYSTEM.format(team="Red")),
        HumanMessage(content="Who has the puck, how far is he from the Blue net, and has Blue's goalie been busy?"),
    ])
    final, calls = summarize_trace(msgs)
    print("Tools used:", [c["tool"] for c in calls])
    print("Answer    :", final)

# 5 ---------------------------------------------------------------------------
header("5. LangGraph ReAct coach -> structured CoachPlan (chain of chains)")
print("Governing system message:\n" + prompts.COACH_SYSTEM.format(team="Red")[:600], "...")
coach = Coach("Red", lambda: SAMPLE_STATE, lambda: SAMPLE_EVENTS,
              llm=None if args.dry_run else coach_llm(), mock=args.dry_run)
result = coach.think("We are tied; be brave but do not leave the goalie alone.")
print("\nTools used :", [c["tool"] for c in result.tool_calls] or "(mock coach)")
print("Tactic     :", result.plan.tactic)
print("Assessment :", result.plan.assessment)
for ins in result.plan.instructions:
    print(f"  {ins.position:<8} {ins.instruction}")
if result.error:
    print("Coach error (fallback used):", result.error)
