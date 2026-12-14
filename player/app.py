"""Agent Control Panel - one LLM hockey player (Streamlit).

    streamlit run player/app.py
"""

from __future__ import annotations

import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import streamlit as st  # noqa: E402

from hockey_ai import prompts  # noqa: E402
from hockey_ai.chains import preview_messages, stream_commentary  # noqa: E402
from hockey_ai.llm_factory import MissingAPIKey, get_settings, load_streamlit_secrets, make_chat_model  # noqa: E402
from hockey_ai.rink_client import RinkClient  # noqa: E402
from player.agent_loop import AgentLoop  # noqa: E402
from player.brain import make_player_chain  # noqa: E402

st.set_page_config(page_title="Agentic Hockey - Player", page_icon="🏒", layout="wide")
load_streamlit_secrets()  # NVIDIA_API_KEY from .streamlit/secrets.toml or Streamlit Cloud secrets
settings = get_settings()

# A plain dict bridges the background thread and Streamlit reruns
if "shared" not in st.session_state:
    st.session_state.shared = {"persona": "", "override": "", "latest": None, "log": []}
    st.session_state.loop = None
    st.session_state.thread = None
shared = st.session_state.shared
running = st.session_state.thread is not None and st.session_state.thread.is_alive()

st.title("🏒 Agentic Hockey - Player Control Panel")

with st.sidebar:
    st.header("Connection")
    server = st.text_input("Rink server IP", "localhost", disabled=running)
    port = st.number_input("Port", 1, 65535, 8000, disabled=running)
    st.header("Identity")
    team = st.selectbox("Team", ["Red", "Blue"], disabled=running)
    position = st.selectbox("Position", ["Center", "Wing", "Defense", "Goalie"], disabled=running)
    name = st.text_input("Agent name", max_chars=30, disabled=running)
    st.header("Brain")
    brain = st.radio("Decision maker", ["NVIDIA NIM", "Mock (offline rules)"],
                     index=1 if settings.mode == "mock" else 0, disabled=running)
    model = st.text_input("Player model", settings.player_model, disabled=running)
    structured = st.radio("Structured output", ["native", "parser"],
                          index=0 if settings.structured_mode != "parser" else 1, disabled=running,
                          help="native = llm.with_structured_output(HockeyAction); "
                               "parser = format instructions + JsonOutputParser")
    few_shot = st.checkbox("Few-shot examples", True, disabled=running)
    cycle = st.slider("Seconds between decisions", 0.8, 5.0, 1.5, 0.1, disabled=running)
    st.caption("Local NIM: set NIM_BASE_URL in .env" if not settings.is_local else f"Local NIM: {settings.base_url}")

# --- System prompt (persona) and live override --------------------------------
default_persona = prompts.persona_for(team, position, name)
# follow the team/position selection until the user edits the persona themselves
if not shared["persona"] or shared["persona"] == shared.get("persona_auto"):
    shared["persona"] = default_persona
shared["persona_auto"] = default_persona
col_a, col_b = st.columns([3, 2])
with col_a:
    persona = st.text_area("System prompt (persona)", value=shared["persona"], height=110,
                           help="SystemMessage: sets the global persona and rules for every decision.")
    shared["persona"] = persona
with col_b:
    shared["override"] = st.text_input(
        "Live behaviour override", shared["override"], max_chars=500,
        help="Injected into the human message each cycle, inside <<< >>> so it cannot change the output format.",
        placeholder="e.g. play defensively, never leave the slot",
    )

# --- Start / stop ---------------------------------------------------------------
c1, c2 = st.columns([1, 3])
with c1:
    if not running and st.button("▶ Start auto-play", type="primary"):
        try:
            chain = make_player_chain(mock=brain.startswith("Mock"), model=model,
                                      structured_mode=structured, few_shot=few_shot)
        except MissingAPIKey as e:
            st.error(str(e))
            st.stop()

        def on_iteration(res):
            shared["latest"] = res
            shared["log"] = (shared["log"] + [res])[-25:]

        loop = AgentLoop(
            client=RinkClient(server, int(port)), chain=chain, team=team, position=position, agent_name=name,
            get_persona=lambda: shared["persona"], get_override=lambda: shared["override"],
            on_iteration=on_iteration, stop_event=threading.Event(), cycle_delay=cycle,
        )
        th = threading.Thread(target=loop.run, daemon=True, name="hockey-agent")
        th.start()
        st.session_state.loop, st.session_state.thread = loop, th
        st.rerun()
    if running and st.button("■ Stop"):
        st.session_state.loop.stop_event.set()
        st.session_state.thread.join(timeout=3)
        st.session_state.thread = None
        st.rerun()
with c2:
    if running:
        st.success("Agent is playing")
    else:
        st.info("Agent is stopped")


# --- Live debug console -----------------------------------------------------------
@st.fragment(run_every=1.0)
def debug_console() -> None:
    res = shared.get("latest")
    if res is None:
        st.caption("Waiting for the first cycle...")
        return
    s = res.state or {}
    score = s.get("score", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score (R-B)", f"{score.get('Red', 0)} - {score.get('Blue', 0)}")
    m2.metric("Phase", s.get("match_state", "?"))
    m3.metric("Last action", res.action.short())
    if brain.startswith("Mock"):
        m4.metric("Brain", "mock rules")
    else:
        m4.metric("LLM latency", f"{res.latency:.1f}s" if res.used_llm else "no call")
    if res.fallback_reason:
        st.warning(res.fallback_reason)
    left, right = st.columns(2)
    with left:
        st.markdown("**Reasoning (chain-of-thought field)**")
        st.write(res.action.reasoning or "-")
        st.markdown("**Structured output (HockeyAction)**")
        st.json(res.action.model_dump())
        st.caption(f"Server: {res.server_result}")
    with right:
        st.markdown("**Situation report sent to the LLM**")
        st.code(res.situation or "-", language=None)
        st.markdown("**Episodic memory**")
        st.write(res.memory or "-")
    with st.expander("Recent decisions"):
        rows = [{"#": r.cycle, "time": r.timestamp, "phase": (r.state or {}).get("match_state"),
                 "action": r.action.short(), "result": r.server_result, "reasoning": r.action.reasoning}
                for r in reversed(shared["log"])]
        st.dataframe(rows, hide_index=True)


# --- Live rink, embedded (the rink's /rink web viewer) -----------------------------
if st.toggle("🏟️ Show the live rink", value=True):
    rink_url = f"http://{server}:{int(port)}/rink"
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(rink_url, height=700)
    else:                              # older Streamlit
        import streamlit.components.v1 as components
        components.iframe(rink_url, height=700, scrolling=False)
    st.caption(f"Live view from http://{server}:{int(port)}/rink - box score at /scoreboard")

st.subheader("Debug console")
debug_console()

# --- Prompt preview: the exact message payload ----------------------------------------
with st.expander("🔍 Preview the prompt payload (System / few-shot / history / Human)"):
    if st.button("Build preview from the live rink"):
        try:
            state = RinkClient(server, int(port)).get_state()
            msgs = preview_messages({"state": state, "team": team, "position": position, "name": name,
                                     "persona": shared["persona"], "override": shared["override"]},
                                    structured_mode=structured, few_shot=few_shot)
            for m in msgs:
                st.markdown(f"**{m.type.upper()}**")
                st.code(m.content, language=None)
        except Exception as e:
            st.error(f"Could not reach the rink: {e}")

# --- Streaming commentary (temperature + .stream) --------------------------------------
st.subheader("🎙️ Commentary booth")
style = st.selectbox("Announcer style", ["excitable", "dry British", "old-time radio", "pirate"], index=0)
if st.button("Call the last plays"):
    try:
        client = RinkClient(server, int(port))
        state, events = client.get_state(), client.get_events()
        llm = make_chat_model(settings.player_model, temperature=0.8, max_tokens=200)
        st.write_stream(stream_commentary(llm, state, events, style))
    except MissingAPIKey as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Commentary failed: {e}")
