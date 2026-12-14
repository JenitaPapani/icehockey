"""Post-game Intelligence Pipeline -- Lessons [40-43] and [61-62].

Mirrors the course assessment ("Decode the BuyBuy complaint log") with
hockey scout reports instead of customer e-mails:

    Phase 1  Extraction (map):  one report  -> prompt | llm | JsonOutputParser -> ReportAnalysis
    Phase 2  Summary (reduce):  all analyses -> prompt | llm | StrOutputParser  -> insight sentence
    Glue:    RunnableLambda(analyze_all) | RunnableLambda(format_dict) | summary_chain

``run_assessment`` is the validation checkpoint: it compares the summary
with the answer key and prints PASS / FAIL lines.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda

from hockey_ai import prompts
from hockey_ai.schemas import MatchTags, ReportAnalysis

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "scout_reports.json"


# ------------------------------------------------------------------ data
def load_scout_reports(path: str | Path = SAMPLE_PATH) -> tuple[list[str], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [r["report"] for r in data["reports"]], data["answer_key"]


def reports_from_events(events: Iterable[dict]) -> list[str]:
    """Turn a live game's play-by-play into 'scout reports' (goals and giveaways)."""
    return [e["text"] for e in events if e.get("type") in ("goal", "turnover")]


def ground_truth_from_events(events: Iterable[dict]) -> dict:
    events = list(events)
    giveaways = Counter(e["player"] for e in events if e.get("type") == "turnover" and e.get("player"))
    goal_locs = Counter((e.get("detail") or {}).get("location") for e in events if e.get("type") == "goal")
    goal_locs.pop(None, None)
    return {
        "most_negative_player": giveaways.most_common(1)[0][0] if giveaways else None,
        "top_goal_location": goal_locs.most_common(1)[0][0] if goal_locs else None,
    }


# ------------------------------------------------------------- phase 1: map
def build_extraction_chain(llm) -> Runnable:
    parser = JsonOutputParser(pydantic_object=ReportAnalysis)
    prompt = prompts.EXTRACTION_PROMPT.partial(format_instructions=parser.get_format_instructions())
    return prompt | llm | parser


def analyze_all(extraction_chain: Runnable, reports: list[str], max_concurrency: int = 5) -> list[dict]:
    """Fan out: one extraction per report, run in parallel with .batch()."""
    results = extraction_chain.batch(
        [{"report": r} for r in reports],
        config={"max_concurrency": max_concurrency},
        return_exceptions=True,
    )
    cleaned = []
    for r in results:
        if isinstance(r, Exception) or not isinstance(r, dict):
            continue
        try:
            cleaned.append(ReportAnalysis.model_validate(r).model_dump())
        except Exception:
            continue
    return cleaned


def format_dict(analyses: list[dict]) -> dict:
    """Package the list for the summary prompt."""
    return {"analyses": json.dumps(analyses, indent=1)}


# ---------------------------------------------------------- phase 2: reduce
def build_summary_chain(llm) -> Runnable:
    return prompts.SUMMARY_PROMPT | llm | StrOutputParser()


def build_intelligence_pipeline(llm, max_concurrency: int = 5) -> Runnable:
    """End-to-end LCEL pipeline: list[str] reports -> insight string."""
    extraction = build_extraction_chain(llm)
    return (
        RunnableLambda(lambda reports: analyze_all(extraction, reports, max_concurrency))
        | RunnableLambda(format_dict)
        | build_summary_chain(llm)
    )


def deterministic_summary(analyses: list[dict]) -> dict:
    """Do the counting in Python (LLMs are weak at arithmetic) to cross-check the LLM."""
    neg = Counter(a["player"] for a in analyses if a.get("sentiment") == "negative")
    goals = Counter(a["shot_location"] for a in analyses if a.get("event_type") == "goal")
    return {
        "most_negative_player": neg.most_common(1)[0][0] if neg else None,
        "top_goal_location": goals.most_common(1)[0][0] if goals else None,
        "negative_counts": dict(neg),
        "goal_location_counts": dict(goals),
    }


# ---------------------------------------------------------- baselines
def build_mock_chain() -> Runnable:
    """The naive 'mock chain' from the assessment slides: it runs, but knows nothing."""
    return RunnableLambda(lambda _reports: "What a game! Both teams played hard.") | StrOutputParser()


def keyword_baseline(reports: list[str]) -> str:
    """Counting keywords instead of understanding them (this is what the LLM must beat).

    Picks the most *mentioned* name and the most *mentioned* location - which is
    not the same as the most criticised player or the place most goals came from.
    """
    stop = {"Red", "Blue", "D", "What", "Ugh", "Third", "Pure", "Ugly", "Credit", "Best", "Wrist",
            "A", "The", "But", "Coach", "Some", "AGAIN"}
    names = Counter(w for r in reports for w in re.findall(r"\b[A-Z][a-zA-Z]+\b", r) if w not in stop)
    locs = Counter()
    for r in reports:
        low = r.lower()
        for loc in ("slot", "left circle", "right circle", "point", "behind the net"):
            locs[loc.replace(" ", "_")] += low.count(loc)
    top_name = names.most_common(1)[0][0] if names else "unknown"
    top_loc = locs.most_common(1)[0][0] if locs else "unknown"
    return (f"The player with the most negative reports is {top_name}. "
            f"The shot location that produced the most goals is {top_loc}.")


# ---------------------------------------------------------- checkpoint
def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", (s or "").lower()).strip()


def run_assessment(summary: str, answer_key: dict, verbose: bool = True) -> bool:
    """Validation checkpoint (like ``run_assessment`` in Notebook 61)."""
    text = _norm(summary)
    checks = [
        ("player with the most negative reports", answer_key.get("most_negative_player")),
        ("shot location with the most goals", answer_key.get("top_goal_location")),
    ]
    ok_all = True
    for label, expected in checks:
        ok = bool(expected) and _norm(str(expected)) in text
        ok_all &= ok
        if verbose:
            tag = "[PASS]" if ok else "[FAIL]"
            verdict = "correctly identified" if ok else "did NOT correctly identify"
            print(f"{tag} Your chain {verdict} the {label} (expected: {expected}).")
    if verbose:
        print("STATUS:", "Assessment complete - well played!" if ok_all else "Assessment incomplete")
    return ok_all


# ---------------------------------------------------------- tagging (40-43 nb3)
def build_tagging_chain(llm) -> Runnable:
    """Commentary paragraph -> MatchTags(events=[TaggedEvent, ...])."""
    return prompts.TAGGING_PROMPT | llm.with_structured_output(MatchTags)
