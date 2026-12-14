"""Lesson [40-43] Mastering Structured Output - with hockey.

Manual JSON prompting -> fragility -> Pydantic + JsonOutputParser ->
with_structured_output -> extraction / document tagging.

    python lessons/l4_structured_output.py [--dry-run]
"""

import json

from _common import SAMPLE_STATE, header, llm, parse_args

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from hockey_ai.analysis import build_tagging_chain
from hockey_ai.chains import build_decision_chain
from hockey_ai.schemas import HockeyAction

args = parse_args(__doc__)
model = None if args.dry_run else llm(temperature=0.0)
cities = [{"city": c} for c in ("Toronto", "Montreal", "Boston", "Edmonton")]

# 1 ---------------------------------------------------------------------------
header("1. Baseline: manual JSON prompting")
manual = ChatPromptTemplate.from_template("Generate JSON about the NHL team based in: {city}")
print(manual.invoke(cities[0]).to_string())
if not args.dry_run:
    raw = (manual | model | StrOutputParser()).batch(cities)
    for city, text in zip(cities, raw):
        try:
            keys = list(json.loads(text.strip().strip("`").removeprefix("json")).keys())
            print(f"{city['city']:<9} keys: {keys}")
        except Exception:
            print(f"{city['city']:<9} NOT valid JSON: {text[:80]!r}...")
    print("-> inconsistent key names / types / fences = the fragility of unconstrained generation")


# 2 ---------------------------------------------------------------------------
header("2. The Pydantic blueprint + JsonOutputParser (format instructions injected)")


class NHLTeam(BaseModel):
    """Information about an NHL team."""
    team_name: str = Field(description="Full team name")
    city: str = Field(description="Home city")
    founded_year: int = Field(description="Year the franchise was founded")
    conference: str = Field(description="Eastern or Western")


parser = JsonOutputParser(pydantic_object=NHLTeam)
print(parser.get_format_instructions()[:700], "...")
if not args.dry_run:
    prompt = ChatPromptTemplate.from_template(
        "Return information about the NHL team based in {city}.\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    for team in (prompt | model | parser).batch(cities):
        print(team)

# 3 ---------------------------------------------------------------------------
header("3. The ultimate abstraction: llm.with_structured_output(Model)")
if not args.dry_run:
    structured = model.with_structured_output(NHLTeam)
    t = structured.invoke("Tell me about the NHL team based in Pittsburgh.")
    print(type(t).__name__, "->", t)

# 4 ---------------------------------------------------------------------------
header("4. The game schema: HockeyAction (validators clamp and normalise sloppy output)")
print(json.dumps(HockeyAction.model_json_schema()["properties"], indent=1)[:900], "...")
sloppy = {"reasoning": "go!", "skate_to_x": 1450, "skate_to_y": -20, "action": "Slapshot", "power": 3}
print("\nSloppy model output :", sloppy)
print("After validation    :", HockeyAction.model_validate(sloppy).model_dump())
if not args.dry_run:
    for mode in ("native", "parser"):
        out = build_decision_chain(model, structured_mode=mode).invoke(
            {"state": SAMPLE_STATE, "team": "Red", "position": "Center"})
        print(f"{mode:<6} ->", out["action"].model_dump(), "(fallback)" if out["fallback"] else "")

# 5 ---------------------------------------------------------------------------
header("5. From generation to extraction: document tagging with List[TaggedEvent]")
commentary = ("Frosty coughed it up behind his own net and Moose pounced, but Brick made a huge pad save. "
              "Thirty seconds later Sparky ripped one from the left circle - GOAL Red! "
              "Then Tank flattened Glacier with a clean hit along the boards.")
print(commentary)
if not args.dry_run:
    tags = build_tagging_chain(model).invoke({"commentary": commentary})
    for e in (tags.events if tags else []):
        print("  ", e.model_dump())
