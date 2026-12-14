"""Run one agent from the terminal (no Streamlit needed).

    python -m player.cli --team Red --position Center --name Sparky
    python -m player.cli --team Blue --position Goalie --mock      # offline rule-based brain
"""

from __future__ import annotations

import argparse
import threading

from hockey_ai.llm_factory import MissingAPIKey
from hockey_ai.rink_client import RinkClient
from player.agent_loop import AgentLoop, IterationResult
from player.brain import make_player_chain


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic Hockey - single player agent")
    ap.add_argument("--server", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--team", choices=["Red", "Blue"], default="Red")
    ap.add_argument("--position", choices=["Goalie", "Defense", "Center", "Wing"], default="Center")
    ap.add_argument("--name", default="")
    ap.add_argument("--mock", action="store_true", help="rule-based brain, no API key needed")
    ap.add_argument("--model", default=None)
    ap.add_argument("--structured", choices=["native", "parser"], default=None)
    ap.add_argument("--cycle", type=float, default=1.5, help="seconds between decisions")
    ap.add_argument("--override", default="", help="tactical note added to every prompt")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    try:
        chain = make_player_chain(mock=args.mock or None, model=args.model, structured_mode=args.structured)
    except MissingAPIKey as e:
        raise SystemExit(str(e))

    def show(r: IterationResult) -> None:
        if args.quiet:
            return
        st = r.state or {}
        tag = "mock" if args.mock else ("LLM " if r.used_llm else "rule")
        extra = f"  [{r.fallback_reason}]" if r.fallback_reason else ""
        print(f"#{r.cycle:<4} {st.get('match_state', '?'):<12} {tag} {r.latency:4.1f}s  "
              f"{r.action.short():<28} {r.server_result:<28} {r.action.reasoning[:70]}{extra}")

    loop = AgentLoop(
        client=RinkClient(args.server, args.port),
        chain=chain,
        team=args.team,
        position=args.position,
        agent_name=args.name,
        get_override=lambda: args.override,
        on_iteration=show,
        stop_event=threading.Event(),
        cycle_delay=args.cycle,
    )
    print(f"{args.team} {args.position} ({args.name or 'no name'}) -> http://{args.server}:{args.port}  "
          f"brain={'mock' if args.mock else 'NIM'}   Ctrl+C to stop")
    try:
        loop.run()
    except KeyboardInterrupt:
        loop.stop_event.set()
        print("\nstopped")


if __name__ == "__main__":
    main()
