"""Team Dashboard - Coach agent + 4 player agents (Streamlit).

    streamlit run team/app.py
    streamlit run team/app.py --server.port 8502     # second team on the same laptop
"""

from __future__ import annotations

import contextlib
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st  # noqa: E402

from hockey_ai.analysis import (  # noqa: E402
    analyze_all,
    build_extraction_chain,
    build_summary_chain,
    deterministic_summary,
    format_dict,
    ground_truth_from_events,
    reports_from_events,
    run_assessment,
)
from hockey_ai.llm_factory import MissingAPIKey, get_settings, load_streamlit_secrets, make_chat_model  # noqa: E402
from hockey_ai.schemas import POSITIONS  # noqa: E402
from team.builder import build_team  # noqa: E402
from team.orchestrator import TeamSettings  # noqa: E402

st.set_page_config(page_title="Agentic Hockey - Team", page_icon="🏒", layout="wide")
load_streamlit_secrets()  # NVIDIA_API_KEY from .streamlit/secrets.toml or Streamlit Cloud secrets
settings = get_settings()

if "orch" not in st.session_state:
    st.session_state.orch = None
orch = st.session_state.orch
running = orch is not None and orch.running

st.title("🏒 Agentic Hockey - Team Dashboard")

with st.sidebar:
    st.header("Team")
    server = st.text_input("Rink server IP", "localhost", disabled=running)
    port = st.number_input("Port", 1, 65535, 8000, disabled=running)
    team = st.selectbox("Team colour", ["Red", "Blue"], disabled=running)
    suffix = st.text_input("Name suffix", "Bot", disabled=running, help="Shown on the rink as e.g. RedBot (Center)")
    st.header("Brains")
    mock = st.radio("Decision makers", ["NVIDIA NIM", "Mock (offline rules)"],
                    index=1 if settings.mode == "mock" else 0, disabled=running).startswith("Mock")
    player_model = st.text_input("Player model", settings.player_model, disabled=running)
    coach_model = st.text_input("Coach model (tool calling)", settings.coach_model, disabled=running)
    structured = st.radio("Structured output", ["native", "parser"], disabled=running,
                          index=0 if settings.structured_mode != "parser" else 1)
    use_langgraph = st.checkbox("Coach uses LangGraph ReAct", True, disabled=running,
                                help="Off = the hand-written bind_tools loop")
    st.header("Pace")
    cycle = st.slider("Seconds between team decisions", 1.0, 8.0, 3.0, 0.5, disabled=running)
    coach_every = st.slider("Coach plan every (s)", 4, 30, 10, disabled=running)
    rpm = st.number_input("Max LLM requests / minute", 4, 1000, 40, disabled=running,
                          help="Hosted keys are rate limited; lower this if you see HTTP 429 errors.")

c1, c2, c3 = st.columns([1, 1, 3])
with c1:
    if not running and st.button("▶ Start team", type="primary"):
        ts = TeamSettings(team=team, name_prefix=suffix, cycle_delay=cycle, coach_interval=coach_every, rpm_limit=int(rpm))
        try:
            orch = build_team(server, int(port), team, mock=mock, player_model=player_model,
                              coach_model=coach_model, structured_mode=structured, settings=ts,
                              use_langgraph=use_langgraph)
        except MissingAPIKey as e:
            st.error(str(e))
            st.stop()
        orch.start()
        st.session_state.orch = orch
        st.rerun()
with c2:
    if running and st.button("■ Stop team"):
        orch.stop()
        st.rerun()
with c3:
    if orch is not None:
        orch.coach_note = st.text_input("Head-coach note to the AI coach and players (max 500 chars)",
                                        orch.coach_note, max_chars=500,
                                        placeholder="e.g. we are tired, play the trap and protect the slot")


@st.fragment(run_every=1.0)
def live_panels() -> None:
    o = st.session_state.orch
    if o is None:
        st.info("Configure the team in the sidebar and press Start.")
        return
    s = o.latest_state or {}
    sc = s.get("score", {})
    m = st.columns(5)
    m[0].metric("Score (R-B)", f"{sc.get('Red', 0)} - {sc.get('Blue', 0)}")
    m[1].metric("Phase", s.get("match_state", "?"))
    m[2].metric("Status", o.status)
    m[3].metric("Batch latency", f"{o.last_batch_latency:.1f}s")
    m[4].metric("LLM calls last min", o.limiter.used_last_minute())

    st.subheader("🧠 Coach (ReAct agent)")
    if o.plan is None:
        st.caption("No plan yet - the coach thinks once the puck is in play.")
    else:
        st.markdown(f"**Tactic:** `{o.plan.tactic}`  \n{o.plan.assessment}")
        latest = o.coach_history[0] if o.coach_history else None
        if latest and latest.tool_calls:
            st.caption("Tools called: " + " -> ".join(f"{c['tool']}({c['args'] or ''})" for c in latest.tool_calls))
        if latest and latest.error:
            st.warning(f"Coach fell back to a rule-based plan: {latest.error[:200]}")

    cols = st.columns(len(POSITIONS))
    for col, pos in zip(cols, POSITIONS):
        d = o.debug[pos]
        with col:
            st.markdown(f"### {pos}")
            st.markdown(f"**{d.action.short()}**" + ("  ⚠️ fallback" if d.fallback else ""))
            st.caption(d.action.reasoning or "-")
            st.caption(f"Coach: {d.coach_instruction or '-'}")
            st.caption(f"Memory: {d.memory or '-'}")
            st.caption(f"Rink: {d.result or '-'}")


# --- Live rink, embedded (the rink's /rink web viewer) -----------------------------
if st.toggle("🏟️ Show the live rink", value=True):
    rink_url = f"http://{server}:{int(port)}/rink"
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(rink_url, height=700)
    else:                              # older Streamlit
        import streamlit.components.v1 as components
        components.iframe(rink_url, height=700, scrolling=False)
    st.caption(f"Live view from http://{server}:{int(port)}/rink - box score at /scoreboard")

live_panels()

if orch is not None:
    with st.expander("🎛️ Per-player overrides"):
        for pos in POSITIONS:
            orch.overrides[pos] = st.text_input(pos, orch.overrides.get(pos, ""), max_chars=500, key=f"ov_{pos}")

    with st.expander("💬 Ask the coach (tool-using agent)"):
        q = st.text_input("Question", "Who is their most dangerous shooter and where do they shoot from?")
        if st.button("Ask"):
            with st.spinner("Coach is thinking and calling tools..."):
                answer, calls = orch.coach.ask(q)
            st.write(answer)
            if calls:
                st.caption("Tools used: " + ", ".join(c["tool"] for c in calls))

    with st.expander("📊 Post-game Intelligence Pipeline (map-reduce over this game's play-by-play)"):
        st.caption("Phase 1 extracts each goal/giveaway line into JSON (batched); Phase 2 summarises. "
                   "Ground truth comes from the rink's own structured events.")
        if st.button("Analyse this game"):
            events = list(orch.events)
            reports = reports_from_events(events)
            if not reports:
                st.warning("No goals or giveaways logged yet.")
            else:
                try:
                    llm = make_chat_model(settings.player_model, temperature=0)
                    with st.spinner(f"Analysing {len(reports)} reports..."):
                        analyses = analyze_all(build_extraction_chain(llm), reports)      # phase 1 (map)
                        summary = build_summary_chain(llm).invoke(format_dict(analyses))  # phase 2 (reduce)
                    st.markdown(f"**LLM insight:** {summary}")
                    st.markdown("**Python cross-check of the extracted JSON:**")
                    st.json(deterministic_summary(analyses))
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        run_assessment(summary, ground_truth_from_events(events))
                    st.code(buf.getvalue(), language=None)
                except MissingAPIKey as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Pipeline failed: {e}")
