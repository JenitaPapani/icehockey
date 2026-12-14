"""hockey_ai - the LLM side of Agentic Hockey.

Module          Course section
--------------  -----------------------------------------------
llm_factory     [10-16] NIMs, OpenAI client, ChatNVIDIA, temperature
prompts         [10-16] templates / iteration, [30-35] messages, few-shot, CoT
chains          [20-24] LCEL: Runnables, pipes, RunnableLambda, RunnableParallel, batch, stream
memory          [30-35] simulated memory (chat history + episodic memory)
schemas         [40-43] Pydantic structured output, validation, nested lists
coach_tools     [50-52] @tool functions
coach_agent     [50-52] ReAct agent (LangGraph + hand-written loop)
analysis        [40-43] tagging + [61-62] map-reduce Intelligence Pipeline & run_assessment
rink_math       plain-Python geometry the LLM should not do itself
mock_brain      offline rule-based stand-in (LLM_MODE=mock)
rink_client     HTTP client for the rink server
"""
