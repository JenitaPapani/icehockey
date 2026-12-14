"""Run a whole team (coach + 4 players) from the terminal.

    python -m team.cli --team Red                  # NVIDIA NIM brains
    python -m team.cli --team Blue --mock          # offline sparring partner
"""

from __future__ import annotations

import argparse
import time

from hockey_ai.llm_factory import MissingAPIKey
from team.builder import build_team
from team.orchestrator import TeamSettings


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic Hockey - multi-agent team")
    ap.add_argument("--server", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--team", choices=["Red", "Blue"], default="Red")
    ap.add_argument("--name", default="Bot", help="suffix shown on the rink, e.g. RedBot (Center)")
    ap.add_argument("--mock", action="store_true", help="rule-based players and coach, no API key")
    ap.add_argument("--cycle", type=float, default=None, help="seconds between team decisions")
    ap.add_argument("--coach-interval", type=float, default=None)
    ap.add_argument("--rpm", type=int, default=None, help="max LLM requests per minute")
    ap.add_argument("--no-langgraph", action="store_true", help="use the hand-written tool loop for the coach")
    args = ap.parse_args()

    ts = TeamSettings(team=args.team, name_prefix=args.name)
    if args.cycle:
        ts.cycle_delay = args.cycle
    if args.coach_interval:
        ts.coach_interval = args.coach_interval
    if args.rpm:
        ts.rpm_limit = args.rpm
    try:
        orch = build_team(args.server, args.port, args.team, mock=args.mock or None, settings=ts,
                          use_langgraph=not args.no_langgraph)
    except MissingAPIKey as e:
        raise SystemExit(str(e))

    orch.start()
    print(f"{args.team} team on http://{args.server}:{args.port}  brain={'mock' if args.mock else 'NIM'}  Ctrl+C to stop")
    last_plan = None
    try:
        while True:
            time.sleep(2)
            st = orch.latest_state or {}
            sc = st.get("score", {})
            acts = "  ".join(f"{p[0]}:{orch.debug[p].action.short()}" for p in ts.positions)
            print(f"[{orch.status}] {st.get('match_state', '?'):<12} R{sc.get('Red', 0)}-B{sc.get('Blue', 0)} "
                  f"batch {orch.last_batch_latency:4.1f}s  rpm {orch.limiter.used_last_minute():>3}  {acts}")
            if orch.plan is not None and orch.plan is not last_plan:
                last_plan = orch.plan
                print(f"   COACH [{orch.plan.tactic}] {orch.plan.assessment}")
                calls = orch.coach_history[0].tool_calls if orch.coach_history else []
                if calls:
                    print("   tools used:", ", ".join(c["tool"] for c in calls))
    except KeyboardInterrupt:
        orch.stop()
        print("\nstopped")


if __name__ == "__main__":
    main()
