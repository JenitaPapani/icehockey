"""Agentic Hockey Arena - everything in ONE Streamlit app (works on Streamlit Community Cloud).

The rink server, both teams and the live view all run inside this app:

    streamlit run streamlit_app.py

Where the NVIDIA key comes from (never from the code, never from GitHub):
  1. Streamlit Cloud: App settings -> Secrets ->  NVIDIA_API_KEY = "nvapi-..."
  2. Locally: .streamlit/secrets.toml or .env   (both are in .gitignore)
  3. Or typed into the password box in the sidebar (kept only in this browser session's memory)
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import requests  # noqa: E402
import streamlit as st  # noqa: E402

from hockey_ai.llm_factory import MissingAPIKey, get_settings, load_streamlit_secrets  # noqa: E402
from hockey_ai.svg_rink import render_svg  # noqa: E402
from rink.web import game_report_markdown  # noqa: E402
from team.builder import build_team  # noqa: E402
from team.orchestrator import TeamSettings  # noqa: E402

st.set_page_config(page_title="Agentic Hockey Arena", page_icon="🏒", layout="wide")
load_streamlit_secrets()
settings = get_settings()


# ----------------------------------------------------------------- embedded rink
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@st.cache_resource(show_spinner="Flooding the ice...")
def embedded_rink() -> dict:
    """Start the rink (REST API + 60 Hz physics) once per app process."""
    import uvicorn

    from rink import api
    from rink.physics import PhysicsEngine
    from rink.state import StateManager

    sm = StateManager()
    api.state_manager = sm
    physics = PhysicsEngine(sm)
    threading.Thread(target=physics.run, daemon=True, name="rink-physics").start()
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True, name="rink-api").start()
    for _ in range(50):
        try:
            requests.get(f"http://127.0.0.1:{port}/api/state", timeout=0.5)
            break
        except Exception:
            time.sleep(0.1)
    return {"sm": sm, "port": port}


rink = embedded_rink()
sm = rink["sm"]


def control(fn_name: str) -> None:
    if sm.acquire():
        try:
            getattr(sm, fn_name)()
        finally:
            sm.release()


# ----------------------------------------------------------------- API key handling
def secret_key() -> str:
    """Key from Streamlit secrets / .env. The value is never displayed."""
    return (os.getenv("NVIDIA_API_KEY") or "").strip()


if "teams" not in st.session_state:
    st.session_state.teams = {"Red": None, "Blue": None}
if "typed_key" not in st.session_state:
    st.session_state.typed_key = ""
teams = st.session_state.teams
running = any(o is not None and o.running for o in teams.values())

st.title("🏒 Agentic Hockey Arena")
st.caption("Rink server, two AI teams (Coach + Goalie, Defense, Center, Wing) and the live game - all in one app.")

with st.sidebar:
    st.header("🔐 NVIDIA API key")
    if secret_key():
        st.success("Key loaded from Streamlit secrets / .env (hidden).")
    else:
        st.session_state.typed_key = st.text_input(
            "Paste your key (nvapi-...)", value=st.session_state.typed_key, type="password",
            help="Kept only in this browser session's memory. It is never saved, logged or shown. "
                 "Get one at build.nvidia.com.",
        )
        if not st.session_state.typed_key:
            st.info("No key yet: choose 'Mock' brains below to play offline.")
    api_key = secret_key() or st.session_state.typed_key.strip() or None

    st.header("Teams")
    brains = {}
    for team, default in (("Red", 0), ("Blue", 1)):
        brains[team] = st.radio(f"{team} brain", ["NVIDIA NIM", "Mock (offline rules)"],
                                index=default if api_key else 1, disabled=running, horizontal=True)
    st.caption("Tip: one NIM team vs a Mock team uses half the API calls.")
    player_model = st.text_input("Player model", settings.player_model, disabled=running)
    coach_model = st.text_input("Coach model", settings.coach_model, disabled=running)
    cycle = st.slider("Seconds between team decisions", 1.5, 8.0, 3.0, 0.5, disabled=running)
    rpm = st.number_input("Max LLM requests / minute (per team)", 4, 1000, 30, disabled=running,
                          help="Hosted keys are rate limited; lower this if you see HTTP 429 errors.")

# ----------------------------------------------------------------- controls
c1, c2, c3, c4 = st.columns(4)
with c1:
    if not running and st.button("▶ Start both teams", type="primary"):
        try:
            for team in ("Red", "Blue"):
                mock = brains[team].startswith("Mock")
                if not mock and not api_key:
                    raise MissingAPIKey("Add your NVIDIA key (sidebar or Streamlit secrets) or choose Mock.")
                ts = TeamSettings(team=team, name_prefix="Bot", cycle_delay=cycle, coach_interval=12,
                                  rpm_limit=int(rpm), stop_on_final=True)
                orch = build_team("127.0.0.1", rink["port"], team, mock=mock, player_model=player_model,
                                  coach_model=coach_model, settings=ts, api_key=None if mock else api_key)
                orch.start()
                teams[team] = orch
            st.rerun()
        except MissingAPIKey as e:
            st.error(str(e))
with c2:
    if st.button("🏒 Drop the puck / resume"):
        control("start_game")
with c3:
    if st.button("🔄 New game"):
        control("new_game")
with c4:
    if running and st.button("■ Stop teams"):
        for o in teams.values():
            if o is not None:
                o.stop()
        st.rerun()


# ----------------------------------------------------------------- live view
@st.fragment(run_every=0.4)
def live() -> None:
    s = sm.read_snapshot()
    clock = int(s["clock"])
    m = st.columns(5)
    m[0].metric("Red", s["score"]["Red"])
    m[1].metric("Blue", s["score"]["Blue"])
    m[2].metric("Period / clock", f"P{s['period']}  {clock // 60}:{clock % 60:02d}")
    m[3].metric("Shots (R-B)", f"{s['shots']['Red']} - {s['shots']['Blue']}")
    m[4].metric("Phase", s["match_state"])
    st.markdown(render_svg(s, sm.state.banner), unsafe_allow_html=True)
    st.caption(s.get("last_event") or "Press 'Start both teams', then 'Drop the puck'.")


live()


@st.fragment(run_every=2.0)
def team_panels() -> None:
    cols = st.columns(2)
    for col, team in zip(cols, ("Red", "Blue")):
        o = teams.get(team)
        with col:
            st.subheader(f"{'🔴' if team == 'Red' else '🔵'} {team} team")
            if o is None:
                st.caption("Not started.")
                continue
            st.caption(f"Status: {o.status} | batch {o.last_batch_latency:.1f}s | "
                       f"LLM calls last min: {o.limiter.used_last_minute()}")
            if o.plan:
                st.markdown(f"**Coach tactic:** `{o.plan.tactic}` - {o.plan.assessment}")
                latest = o.coach_history[0] if o.coach_history else None
                if latest and latest.tool_calls:
                    st.caption("Coach tools: " + " -> ".join(c["tool"] for c in latest.tool_calls))
            for pos, d in o.debug.items():
                flag = " ⚠️" if d.fallback else ""
                st.markdown(f"- **{pos}**: {d.action.short()}{flag} - _{d.action.reasoning[:90]}_")


team_panels()

with st.expander("📜 Play-by-play and game report"):
    events = sm.events_since(0)
    st.write("\n".join(f"- P{e['period']} {e['clock']} - {e['text']}" for e in reversed(events[-25:])) or "No events yet.")
    if sm.acquire():
        try:
            report = game_report_markdown(sm.export_summary())
        finally:
            sm.release()
        st.download_button("Download game report (.md)", report, file_name="hockey_game_report.md")
