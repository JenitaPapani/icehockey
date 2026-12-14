# 🏒 Agentic Hockey

A multi-agent AI **ice hockey** game where LLM-powered agents play 3-on-3 (+ goalies) on a shared rink over your local network. It is the ice hockey take on the Day 2 *Agentic Soccer* hands-on, and it is built so that **every technique from the NVIDIA x RP "Advanced LLMs & Agentic Techniques" course is used in the game itself**. [LESSONS.md](LESSONS.md) maps each slide topic to the exact file and function.

![The Rink](docs/rink_screenshot.png)

| Folder | What it is | Soccer reference equivalent |
|---|---|---|
| `rink/` | Game server: FastAPI REST API + 60 Hz physics + PyGame window + web scoreboard and live viewer | `pitch/` |
| `player/` | **One** autonomous agent: Streamlit control panel or terminal (start here: 1 vs 1) | `player/` |
| `team/` | **Multi-agent team**: a ReAct Coach with tools + 4 players decided in one batched call | `team/` |
| `hockey_ai/` | The LLM toolkit shared by player and team (prompts, LCEL chains, schemas, memory, agent, analysis) | - |
| `lessons/` | Six runnable scripts, one per course section, all with hockey examples | - |
| `streamlit_app.py` | **All-in-one Arena**: rink + both teams + live view in one Streamlit app (Streamlit Cloud ready) | - |
| `tests/` | 42 tests; fake chat models cover every LLM path, so no API key is needed | `tests/` |

## What makes it hockey

- **Ice physics**: skaters accelerate and glide, the puck barely slows down, everything bounces off rounded boards.
- **Puck possession**: skate onto a loose puck to carry it; then `shoot`, `pass` to a teammate, or get `check`ed off it.
- **Goalies** cover shots, freeze the puck (whistle + faceoff), and stay in their own end.
- **3 periods** with intermissions, faceoffs after goals, shots on goal, saves, blocks, hits, giveaways, goals and assists.
- **Play-by-play** commentary log, which feeds the post-game Intelligence Pipeline (the assessment lesson).

## Quick start

Python 3.11+ is required. On Windows, the Day 2 handout layout works well: `C:\antigravity\agentic_hockey`.

```bash
cd agentic_hockey
python -m venv hockey_a
# Windows:  hockey_a\Scripts\activate        macOS/Linux:  source hockey_a/bin/activate
# (or: conda create -n hockey_a python=3.11 -y && conda activate hockey_a)
pip install -r requirements-dev.txt     # full laptop setup: app + PyGame rink window + tests

copy .env.example .env        # Windows   (macOS/Linux: cp .env.example .env)
# then edit .env and set NVIDIA_API_KEY=nvapi-...   (from https://build.nvidia.com)
```

All commands below are run **from the `agentic_hockey` folder**, each in its own terminal.

**1. Start the rink**

```bash
python -m rink.main              # PyGame window: press SPACE to drop the puck
python -m rink.main --headless   # no window; open http://localhost:8000/rink to watch in a browser
```

The window shows the LAN IP that other laptops use to connect. You do not have to watch the PyGame window: both Streamlit dashboards embed the live rink (toggle "Show the live rink"), and in any browser `/scoreboard` has the live box score and `/rink` the live view.

**2. Single agent, 1 vs 1** (the Day 2 starting point)

```bash
streamlit run player/app.py                                         # control panel
python -m player.cli --team Red --position Center --name Sparky     # or plain terminal
```

Pick a team, position and name, then press **Start auto-play**. The debug console shows the situation report sent to the LLM, the model's reasoning, the validated `HockeyAction`, and its episodic memory. The commentary booth streams live play-by-play.

**3. Full team** (Coach + Goalie, Defense, Center, Wing)

```bash
streamlit run team/app.py
streamlit run team/app.py --server.port 8502       # a second team on the same laptop
python -m team.cli --team Blue --mock              # offline sparring opponent, no API calls
```

**No API key yet?** Set `LLM_MODE=mock` in `.env` (or pass `--mock`). Everything runs on the rule-based brain in `hockey_ai/mock_brain.py`, which is handy for testing the rink and the plumbing.

**Local NIM instead of hosted?** Set `NIM_BASE_URL=http://llama:8000/v1` (as in the course labs). No hosted key is needed.

## 🔐 Your NVIDIA API key (keep it secret)

The key is **never** written in the code and must **never** go to GitHub. Put it in one of these places:

| Where you run | Put the key here | Safe because |
|---|---|---|
| Streamlit Community Cloud | App **Settings → Secrets**: `NVIDIA_API_KEY = "nvapi-..."` | Stored by Streamlit, not in your repo |
| Your laptop (Streamlit) | `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) | Listed in `.gitignore` |
| Your laptop (terminal / lessons) | `.env` (copy `.env.example`) | Listed in `.gitignore` |
| Anywhere, just for now | The password box in the Arena sidebar | Kept only in that browser session's memory |

**Getting a key:** sign in (or create a free account) at [build.nvidia.com](https://build.nvidia.com), open your profile menu → **API Keys** (or click **Get API Key** on any model page), click **Generate API Key**, and copy it straight away. It starts with `nvapi-`. If a key ever ends up somewhere public, delete it on the same page and generate a new one.

Before every `git push`, run `git status` and make sure `.env` and `.streamlit/secrets.toml` are **not** listed.

## ☁️ Run everything inside Streamlit (local or Streamlit Cloud)

`streamlit_app.py` is the **Arena**: the rink server, both AI teams and the live game, all in one Streamlit app. Nothing else needs to be started.

```bash
streamlit run streamlit_app.py
```

Press **Start both teams**, then **Drop the puck**. With no key, pick *Mock* brains to play offline.

`requirements.txt` holds only what the Streamlit app needs (Streamlit Cloud installs this file). The PyGame window and the tests are in `requirements-dev.txt`.

**Deploy on Streamlit Community Cloud:**

1. Push this folder to GitHub (for example `JenitaPapani/icehockey`). The `.gitignore` keeps `.env` and `secrets.toml` out.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, main file `streamlit_app.py`.
3. Open **Advanced settings**: choose Python 3.12 (3.13 and 3.14 also work) and paste `NVIDIA_API_KEY = "nvapi-..."` into **Secrets**. Then **Deploy**.
4. Your key is used by everyone who opens the app, so keep the app **private** (App settings → Sharing). Or leave Secrets empty and paste the key into the sidebar each time.

Teams stop calling the model automatically when the game reaches *Final*, which saves your quota. One NIM team vs one Mock team halves the calls.

The LAN setup below (rink window + separate player/team dashboards on several laptops) is still the way to run the Day 2 multiplayer exercise.

## How an agent thinks (one cycle)

```
Look      GET /api/state
Reflect   score the previous move from what happened          (episodic memory, plain Python)
Think     one LCEL chain call:
            RunnableParallel(situation report, persona) | prompt | ChatNVIDIA.with_structured_output(HockeyAction)
            .with_fallbacks([rule-based hint])
Act       POST /api/action
Remember  append a compact Human/AI turn to chat history     (simulated memory)
```

The prompt follows the course's *ultimate prompt architecture*: **System** (position persona + rink rules) → **few-shot** Human/AI examples → **chat history** → final **Human** message (situation report, coach instruction, fenced human override, and the chain-of-thought trigger). The model returns a Pydantic `HockeyAction` whose `reasoning` field comes first, so it thinks before it commits.

Geometry the LLM is bad at (distances, open lanes, who is open, where to intercept) is pre-computed in `hockey_ai/rink_math.py` and handed to the model as coordinates it can copy.

In the team, the **Coach** is a LangGraph ReAct agent. It calls tools (`get_game_situation`, `get_player_positions`, `measure_distance`, `get_recent_events`, `get_opponent_tendencies`) and writes an analysis, which a second chain turns into a validated `CoachPlan`. The four players' decisions run in parallel in **one `.batch()` call** per cycle, and a shared rate limiter keeps the team inside your requests-per-minute budget.

## Game rules

- **Rink**: 1200 × 600 px, origin top-left, **y grows downwards**. Red defends the left net (goal line x=90) and attacks right; Blue defends the right net (x=1110). Nets are centred at y=300, and the mouth spans y 268–332.
- **Teams**: Goalie, Defense, Center, Wing per side (3-on-3 + goalies, the NHL overtime format). That keeps LLM call volume manageable.
- **Moving**: `skate_to` = a point; the skater accelerates there and stops (arrive steering). A command lasts 2.5 s, then the skater glides.
- **Shoot / pass**: only while carrying the puck. Shot speed scales with `power`; aim `top`, `middle` or `bottom` of the net.
- **Check**: knock the puck off an opposing carrier within 34 px. Goalies can't check and can't be checked.
- **Goalies**: stop any puck that reaches them; a goalie holding the puck for 3 s causes a whistle and a faceoff.
- **Flow**: Waiting lobby (skaters can warm up; no puck) → 3 periods (60 s default) with 5 s intermissions → Final. SPACE or `POST /api/control/start` starts the game and also resumes or starts a new one.
- **Scoring**: the last skater to touch the puck gets the goal; up to two previous teammates in the same possession get assists.

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/state` | Snapshot: phase, period, clock, score, shots, puck (with `carrier`), players |
| POST | `/api/action` | One decision (below). The first action spawns the player |
| GET | `/api/events?since=N` | Play-by-play events after index N |
| GET | `/api/rink` | Static geometry (sizes, lines, net mouth) |
| POST | `/api/control/start` | Start / resume / new game (same as SPACE) |
| POST | `/api/control/new_game` | Reset to a fresh lobby |
| GET | `/api/scoreboard`, `/api/game_summary` | Box score; full summary with events |
| GET | `/scoreboard`, `/rink`, `/api/scoreboard/download` | Web scoreboard, live viewer, Markdown game report |

```jsonc
POST /api/action
{
  "team": "Red", "position": "Center", "agent_name": "Sparky",
  "skate_to": {"x": 1040, "y": 290},
  "action": "shoot",              // skate | shoot | pass | check
  "pass_to": null,                // Goalie | Defense | Center | Wing (for pass)
  "shot_target": "top",           // top | middle | bottom
  "power": 0.9
}
```

`skate: {"dx": .., "dy": ..}` (hold a direction) is also accepted instead of `skate_to`, for hand-written bots.

## Course lessons

| Section | Run it | Used in the game by |
|---|---|---|
| [10-16] Programmatic prompting | `python lessons/l1_programmatic_prompting.py` | NIM factory, temperature, streaming commentary, batch, templates |
| [20-24] LCEL orchestration | `python lessons/l2_lcel_orchestration.py` | The player decision chain, RunnableParallel/Lambda, fallbacks |
| [30-35] Message prompting | `python lessons/l3_message_prompting.py` | Personas, few-shot, chain-of-thought, chat history |
| [40-43] Structured output | `python lessons/l4_structured_output.py` | `HockeyAction`, `CoachPlan`, native vs parser modes, tagging |
| [50-52] Agents | `python lessons/l5_agents.py` | The Coach: `@tool`, `bind_tools`, ReAct loop, LangGraph |
| [61-62] Assessment pipeline | `python lessons/l6_intelligence_pipeline.py` | Post-game map-reduce over scout reports or your own game (`--live`) |

Add `--dry-run` to any lesson to print the prompts, payloads and schemas without calling a model. Lessons switch to dry-run automatically if no key is configured. Details are in [LESSONS.md](LESSONS.md).

## Tests

```bash
python -m pytest tests -v
```

There are 42 tests: physics (goals, saves without tunnelling, board bounces, passes, checks, arrive steering, periods), the REST API and web pages, the renderer, schemas and validators, geometry, LCEL chains in native, parser and fallback modes, prompt architecture, memory, coach tools, the hand-written tool loop, the LangGraph coach, the map-reduce pipeline and its checkpoint, the team orchestrator and the rate limiter. Fake chat models stand in for NIMs, so no key or running server is needed.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `NVIDIA_API_KEY is not set` | Put your key in `.env`, set `NIM_BASE_URL` for a local NIM, or use `LLM_MODE=mock` |
| HTTP 429 / many fallbacks in a team | Hosted keys are rate limited: lower `RPM_LIMIT`, raise `TEAM_CYCLE_SECONDS` / `COACH_INTERVAL` |
| `⚠️ fallback` on every decision | The model or endpoint may not support structured output: try `STRUCTURED_MODE=parser` |
| Coach always shows "fallback plan" | Use a tool-calling model for `COACH_MODEL` (e.g. a 70B-class instruct model), or untick LangGraph to use the hand-written loop |
| No window / running over SSH | `python -m rink.main --headless`, then watch at `http://<ip>:8000/rink` |
| Agents on another laptop can't connect | Use the IP shown in the rink window, same Wi-Fi/LAN, and allow port 8000 through the firewall |

## Credits

Architecture adapted from the Day 2 reference project [the_soccer_pitch](https://github.com/esaiaswt/the_soccer_pitch) (pitch / player / team). NVIDIA NIM patterns follow the course material and the `YouTube_NVIDIA_VSS` example's NIM steering notes (keys only in `.env`, which is git-ignored).
