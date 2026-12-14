# Course coverage map

Every slide topic from the six course sections, and where Agentic Hockey uses it. Each section also has a runnable script in `lessons/` (add `--dry-run` to see prompts and payloads without calling a model).

---

## [10-16] Introduction to Prompting: from basic API calls to LangChain

`python lessons/l1_programmatic_prompting.py`

| Slide topic | Where in the project |
|---|---|
| NVIDIA NIM: hosted vs local container | `hockey_ai/llm_factory.py`: `NIM_BASE_URL=http://llama:8000/v1` switches every model to a local NIM |
| Hello World via the OpenAI library | `llm_factory.hello_nim()`, a raw `client.chat.completions.create(...)` payload (lesson section 2) |
| The chat-completion payload (user/assistant roles) | Lesson section 2 prints the request; `player/app.py` "Preview the prompt payload" shows the real one |
| Enter LangChain: `ChatNVIDIA` + `.invoke` | `llm_factory.make_chat_model()`, used by every chain |
| Controlling generation: temperature | Players and data extraction use `temperature=0` (deterministic); commentary uses `0.8` (creative); lesson section 3 compares them |
| Streaming for instant UX | Commentary booth in `player/app.py` → `chains.stream_commentary()` → `st.write_stream` |
| Batching for performance | `team/orchestrator.py`: the whole team's decisions in one `.batch()`; lesson section 5 times `invoke` x4 vs `batch` |
| The art of iterative prompting | `prompts.PLAYER_PROMPT_ITERATIONS`: v1 → v3, each with the gap that motivated the next version (lesson section 6) |
| Specificity & vulnerability mitigation | Human override is fenced in `<<< >>>`, capped at 500 chars, and the prompt says it can never change team, role or output format |
| From one-offs to reusable prompt templates | `prompts.build_player_prompt()`, one template for every team/position |
| Multi-variable templates | `prompts.SCOUTING_TEMPLATE` (`{length}`, `{position}`, `{trait}`, `{tone}`); the player prompt has seven variables |

## [20-24] Mastering LCEL Orchestration

`python lessons/l2_lcel_orchestration.py`

| Slide topic | Where in the project |
|---|---|
| Runnables: `.invoke` / `.batch` / `.stream` | The decision chain is `.invoke`d by one player, `.batch`ed by the team; commentary is `.stream`ed |
| LCEL pipe syntax `template \| llm \| parser` | `chains.build_decider()`: `prompt \| llm.with_structured_output(HockeyAction)` or `prompt \| llm \| JsonOutputParser` |
| The extensibility problem → `RunnableLambda` | `_analyze`, `_to_prompt_vars`, `_require_action`, the rule-based fallback; lesson section 2 shows a plain function has no `.invoke()` |
| Chains of chains | Coach: ReAct agent → `COACH_TO_PLAN_PROMPT \| llm.with_structured_output(CoachPlan)`; analysis: extraction → format → summary |
| Scaling with batch | `analysis.analyze_all()` (one extraction per report), team batch |
| Parallel execution: `RunnableParallel` / dict literal | `chains.build_context_chain()` runs the situation report, persona and passthrough side by side; lesson section 6 builds the slide's sentiment / main player / follow-up graph |
| Formatting parallel outputs | `_to_prompt_vars` merges the parallel branches; lesson section 6 has an `output_formatter` |
| Resilience (bonus) | `.with_fallbacks([...])` keeps a player moving if the LLM fails |

## [30-35] Prompting with Messages

`python lessons/l3_message_prompting.py`

| Slide topic | Where in the project |
|---|---|
| SystemMessage / HumanMessage / AIMessage | Player prompt; `memory.ChatHistory` stores Human/AI pairs |
| Scripting the dialogue (pre-filled AI messages) | Chat history and few-shot examples are pre-filled `AIMessage`s |
| Few-shot prompting | `prompts.FEW_SHOT`: three situation → decision pairs (shoot, check, pass) |
| Structuring few-shot templates | `FewShotChatMessagePromptTemplate` with an `example_prompt` of `("human", ...)`, `("ai", ...)` |
| The System Message: directing the persona | `prompts.POSITION_PERSONAS` (Goalie, Defense, Center, Wing); editable live in the player app |
| Hierarchy of prompt influence | System (rules + persona) → few-shot (format) → final human (the task) |
| Chain-of-thought | `HockeyAction.reasoning` is the first field, and the final human message ends with "Let's think step by step..." (lesson section 4: save-percentage maths) |
| Statelessness & simulating memory | `memory.ChatHistory` (last 3 turns re-sent) + `memory.EpisodicMemory` (reflection scores summarised into one line) |
| The ultimate prompt architecture | `prompts.build_player_prompt()`: System → few-shot → `MessagesPlaceholder("history")` → final human with CoT trigger |

## [40-43] Mastering Structured Output

`python lessons/l4_structured_output.py`

| Slide topic | Where in the project |
|---|---|
| Baseline: manual JSON prompting | Lesson section 1 asks for "JSON about the NHL team in {city}" |
| Batching for throughput | Lesson section 1 `.batch()`es four cities |
| Fragility of unconstrained generation | Lesson section 1 shows inconsistent keys and fences |
| The Pydantic blueprint | `hockey_ai/schemas.py`: `HockeyAction`, `CoachPlan`, `ReportAnalysis`, `MatchTags`; field descriptions are the instructions |
| Format instructions (`JsonOutputParser`) | `STRUCTURED_MODE=parser` injects `parser.get_format_instructions()` into the system prompt |
| LangChain execution pipeline | Raw string → prompt → LLM → parser → validated Python object |
| `with_structured_output` | `STRUCTURED_MODE=native` (default) |
| Type safety / runtime validation | `field_validator`s clamp coordinates and power and normalise "Slapshot" → `shoot`, "winger" → `Wing` |
| From generation to extraction (`List[...]`) | `MatchTags.events: List[TaggedEvent]` |
| Document tagging / nested schemas | `analysis.build_tagging_chain()`; `CoachPlan.instructions: List[PlayerInstruction]` |
| Generative structuring | `ReportAnalysis` reads slangy scout reports ("coughed it up", "fanned on the puck") into typed fields |

## [50-52] The Blueprint of Autonomy: Agents

`python lessons/l5_agents.py`

| Slide topic | Where in the project |
|---|---|
| LLM limitations (math, live data, actions) | Lesson section 1 asks a plain LLM for a live distance; agents get geometry from `rink_math.py` |
| Evolution: base LLM → LLM + tools → agent | Players = LLM + pre-computed data; Coach = full agent |
| Anatomy of a tool (decorator, docstring, type hints) | `hockey_ai/coach_tools.py`: five `@tool`s built by a factory over the live game |
| The tool-calling illusion | Lesson section 3: `llm.bind_tools(tools)` returns `tool_calls`; we execute them locally |
| DAGs vs stateful loops | `coach_agent.run_tool_loop()` (hand-written loop) vs `create_react_agent` (LangGraph graph) |
| The ReAct architecture | `coach_agent.create_coach_graph()`; tool calls are shown in the team dashboard |
| Governing autonomy via system messages | `prompts.COACH_SYSTEM`: the "THINK HARD ... ALWAYS ... NEVER" system message from the slides |

## [61-62] Assessment: NIM Intelligence Pipeline

`python lessons/l6_intelligence_pipeline.py` (or `--live` to analyse the game on your rink)

| Slide topic | Where in the project |
|---|---|
| The mission | `data/scout_reports.json`: ten messy scout reports. Find the player with the most negative reports and the shot location with the most goals |
| Developer's workbench | `ChatNVIDIA` at `temperature=0` + a JSON dataset |
| Validation checkpoint (`run_assessment`) | `analysis.run_assessment()` prints `[PASS]`/`[FAIL]`; the mock chain and keyword counting both fail (they count mentions, not meaning) |
| Two-phase map-reduce | Phase 1 `build_extraction_chain()` (per report) → Phase 2 `build_summary_chain()` |
| The Pydantic filter | `schemas.ReportAnalysis` |
| Phase 1: extraction chain | `EXTRACTION_PROMPT \| llm \| JsonOutputParser(pydantic_object=ReportAnalysis)`, `.batch`ed |
| Phase 2: summarisation chain | `SUMMARY_PROMPT \| llm \| StrOutputParser()` |
| Diagnostic matrix (map vs reduce) | Data tagger persona → data analyst persona |
| Final assembly | `build_intelligence_pipeline()`: `RunnableLambda(analyze_all) \| RunnableLambda(format_dict) \| summary_chain` |
| Bonus: trust but verify | `deterministic_summary()` recounts the extracted JSON in Python |
| Live version | Team dashboard → "Post-game Intelligence Pipeline" analyses your own game's goals and giveaways against the rink's ground truth |

---

## Day 2 hands-on

| Handout step | Agentic Hockey |
|---|---|
| Reference project in `ref/` (pitch, player, team) | `rink/`, `player/`, `team/` |
| Start with a single agent, 1 vs 1 | `streamlit run player/app.py` for Red and `streamlit run player/app.py --server.port 8502` for Blue, or one agent vs `python -m team.cli --team Blue --mock` |
| Team agents vs team agents | `streamlit run team/app.py` per team (use `--server.port 8502` for the second) |
| Players log in over the LAN | Agents use the IP shown in the rink window; the first `POST /api/action` spawns the player |
| Share your project on LinkedIn | Screenshot in `docs/`; `/scoreboard` → "Download game report" gives a shareable recap |
