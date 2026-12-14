"""Lesson [61-62] Assessment: the NIM Intelligence Pipeline - with hockey.

Mission: decode ten unstructured scout reports and find
  * the player with the most NEGATIVE reports, and
  * the shot location that produced the most GOALS.

Two-phase map-reduce: Phase 1 extraction (one report -> JSON, batched) and
Phase 2 summarisation (all JSON -> one sentence). run_assessment checks it.

    python lessons/l6_intelligence_pipeline.py [--dry-run]
    python lessons/l6_intelligence_pipeline.py --live      # analyse the game on your rink
"""

import json
import sys

from _common import header, llm, parse_args

from hockey_ai.analysis import (
    analyze_all,
    build_extraction_chain,
    build_intelligence_pipeline,
    build_mock_chain,
    build_summary_chain,
    deterministic_summary,
    format_dict,
    ground_truth_from_events,
    keyword_baseline,
    load_scout_reports,
    reports_from_events,
    run_assessment,
)

live = "--live" in sys.argv
if live:
    sys.argv.remove("--live")
args = parse_args(__doc__)

if live:
    from hockey_ai.rink_client import RinkClient
    events = RinkClient().game_summary()["events"]
    reports, answer_key = reports_from_events(events), ground_truth_from_events(events)
else:
    reports, answer_key = load_scout_reports()

header("The mission: decode the scout reports")
for i, r in enumerate(reports, 1):
    print(f"{i:>2}. {r}")

# 1 ---------------------------------------------------------------------------
header("1. Validation checkpoint first: naive approaches FAIL")
print("Mock chain:")
run_assessment(build_mock_chain().invoke(reports), answer_key)
print("\nKeyword counting:", keyword_baseline(reports))
run_assessment(keyword_baseline(reports), answer_key)

if args.dry_run:
    from hockey_ai.schemas import ReportAnalysis
    header("Phase 1 schema (what the extraction chain asks for)")
    print(json.dumps(ReportAnalysis.model_json_schema()["properties"], indent=1))
    raise SystemExit(0)

model = llm(temperature=0.0)

# 2 ---------------------------------------------------------------------------
header("2. Phase 1 (map): prompt | llm | JsonOutputParser on ONE report")
extraction = build_extraction_chain(model)
print(extraction.invoke({"report": reports[0]}))

header("   ...then all reports in parallel with .batch()")
analyses = analyze_all(extraction, reports)
for a in analyses:
    print("  ", a)

# 3 ---------------------------------------------------------------------------
header("3. Phase 2 (reduce): prompt | llm | StrOutputParser")
summary = build_summary_chain(model).invoke(format_dict(analyses))
print(summary)
print("\nPython cross-check:", deterministic_summary(analyses))

# 4 ---------------------------------------------------------------------------
header("4. Final assembly: one end-to-end LCEL pipeline")
pipeline = build_intelligence_pipeline(model)
final = pipeline.invoke(reports)
print(final, "\n")
passed = run_assessment(final, answer_key)
if passed:
    print("\nAchievement unlocked: NIM + LangChain Intelligence Pipeline 🏒")
