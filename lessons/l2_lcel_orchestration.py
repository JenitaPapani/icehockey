"""Lesson [20-24] Mastering LCEL Orchestration - with hockey.

Runnables -> the pipe operator -> RunnableLambda -> chains of chains ->
parallel graphs -> batch.

    python lessons/l2_lcel_orchestration.py [--dry-run]
"""

from _common import SAMPLE_EVENTS, SAMPLE_STATE, header, llm, parse_args

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel

from hockey_ai.chains import build_context_chain, build_decision_chain
from hockey_ai.rink_math import analyze

args = parse_args(__doc__)

# 1 ---------------------------------------------------------------------------
header("1. Runnables: one interface (.invoke / .batch / .stream) for everything")
template = ChatPromptTemplate.from_template("Explain the hockey term '{term}' to a beginner in one sentence.")
print("template.invoke ->", template.invoke({"term": "icing"}).to_string())
if not args.dry_run:
    chain = template | llm() | StrOutputParser()  # prompt | llm | parser
    print("chain.invoke    ->", chain.invoke({"term": "icing"}))
    print("chain.batch     ->", chain.batch([{"term": "offside"}, {"term": "five-hole"}]))

# 2 ---------------------------------------------------------------------------
header("2. The extensibility problem -> RunnableLambda")


def where_is_the_puck(state: dict) -> str:
    p = state["puck"]
    return f"Puck at ({p['x']:.0f}, {p['y']:.0f}) carried by {p['carrier'] or 'nobody'}"


try:
    where_is_the_puck.invoke(SAMPLE_STATE)  # plain functions have no .invoke()
except AttributeError as e:
    print("Plain function:", e)
puck_step = RunnableLambda(where_is_the_puck)
print("RunnableLambda :", puck_step.invoke(SAMPLE_STATE))

# 3 ---------------------------------------------------------------------------
header("3. Parallel graphs: RunnableParallel (or a plain dict)")
parallel = RunnableParallel(
    puck=puck_step,
    score=RunnableLambda(lambda s: f"Red {s['score']['Red']} - {s['score']['Blue']} Blue"),
    red_center_zone=RunnableLambda(lambda s: analyze(s, "Red", "Center")["zone"]),
)
print(parallel.invoke(SAMPLE_STATE))
print("\nThe player's context chain does the same with the situation report and the persona:")
ctx = build_context_chain().invoke({"state": SAMPLE_STATE, "team": "Red", "position": "Center"})
print(ctx["situation"])
try:
    build_context_chain().get_graph().print_ascii()
except Exception:
    print("(pip install grandalf to draw the graph as ASCII art)")

# 4 ---------------------------------------------------------------------------
header("4. The whole player brain is one LCEL chain (mock brain here, no API call)")
mock_chain = build_decision_chain(mock=True)
out = mock_chain.batch([{"state": SAMPLE_STATE, "team": "Red", "position": p} for p in ("Goalie", "Defense", "Center", "Wing")])
for o in out:
    print(f"  {o['position']:<8} {o['action'].short():<28} {o['action'].reasoning}")

# 5 ---------------------------------------------------------------------------
header("5. Chains are runnables too: a chain of chains")
note_chain = ChatPromptTemplate.from_template(
    "Write one sentence of play-by-play for this event: {event}")
headline_chain = ChatPromptTemplate.from_template(
    "Turn this sentence into a 6-word newspaper headline: {sentence}")
if args.dry_run:
    print("event -> [note_chain] -> sentence -> [headline_chain] -> headline")
else:
    to_sentence = note_chain | llm(0.5) | StrOutputParser()
    big_chain = to_sentence | RunnableLambda(lambda s: {"sentence": s}) | headline_chain | llm(0.5) | StrOutputParser()
    print(big_chain.invoke({"event": "Sparky scores from the left circle with 3 seconds left"}))

# 6 ---------------------------------------------------------------------------
header("6. Bringing it together: analyse a commentary line along 3 parallel LLM paths")
lines = [e["text"] for e in SAMPLE_EVENTS if e["type"] in ("check", "save", "shot")][:3]
print("Inputs:", *lines, sep="\n  ")
if not args.dry_run:
    model = llm()
    sentiment = ChatPromptTemplate.from_template(
        "One word: is this good or bad for the Red team? {text}") | model | StrOutputParser()
    main_player = ChatPromptTemplate.from_template(
        "Name only the main player in: {text}") | model | StrOutputParser()
    followup = ChatPromptTemplate.from_template(
        "Write one short question a reporter could ask after: {text}") | model | StrOutputParser()
    prep_for_template = RunnableLambda(lambda text: {"text": text})
    parallel_chain = {
        "sentiment": sentiment,
        "main_player": main_player,
        "followup": followup,
        "statement": RunnableLambda(lambda x: x["text"]),
    }
    output_formatter = RunnableLambda(
        lambda d: f"'{d['statement']}'\n   -> {d['sentiment'].strip()} | {d['main_player'].strip()} | {d['followup'].strip()}")
    chain = prep_for_template | parallel_chain | output_formatter
    for result in chain.batch(lines):
        print(result)
