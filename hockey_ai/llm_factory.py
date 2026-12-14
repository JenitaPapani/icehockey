"""Model access -- Lesson [10-16] Introduction to Prompting.

Two ways to reach the same NVIDIA NIM:

1. The raw OpenAI-compatible client ("Hello World via the OpenAI library").
   Verbose: you build the message payload and dig the text out yourself.
2. LangChain's ``ChatNVIDIA``: ``llm.invoke(prompt)``, ``llm.stream(prompt)``,
   ``llm.batch([...])`` -- the Runnable interface used everywhere else.

Hosted vs local NIM
-------------------
* Hosted (default): set ``NVIDIA_API_KEY`` from build.nvidia.com.
* Local NIM container (as in the course labs): set
  ``NIM_BASE_URL=http://llama:8000/v1`` -- no paid key needed.

Offline mock mode
-----------------
``LLM_MODE=mock`` swaps every model for the rule-based brain in
``hockey_ai/mock_brain.py`` so you can test the rink and the plumbing with
no key at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

HOSTED_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Defaults follow the course: 8B instruct for fast per-player decisions, a
# larger model for the coach (needs reliable tool calling).
DEFAULT_PLAYER_MODEL = "meta/llama-3.1-8b-instruct"
DEFAULT_COACH_MODEL = "meta/llama-3.3-70b-instruct"


@dataclass(frozen=True)
class LLMSettings:
    mode: str              # "nim" or "mock"
    api_key: str
    base_url: str          # "" = hosted NIM
    player_model: str
    coach_model: str
    structured_mode: str   # "native" (with_structured_output) or "parser" (JsonOutputParser)

    @property
    def is_local(self) -> bool:
        return bool(self.base_url)


def get_settings() -> LLMSettings:
    return LLMSettings(
        mode=os.getenv("LLM_MODE", "nim").strip().lower(),
        api_key=os.getenv("NVIDIA_API_KEY", "").strip(),
        base_url=os.getenv("NIM_BASE_URL", "").strip(),
        player_model=os.getenv("PLAYER_MODEL", DEFAULT_PLAYER_MODEL).strip(),
        coach_model=os.getenv("COACH_MODEL", DEFAULT_COACH_MODEL).strip(),
        structured_mode=os.getenv("STRUCTURED_MODE", "native").strip().lower(),
    )


class MissingAPIKey(RuntimeError):
    pass


def check_ready(settings: LLMSettings | None = None) -> None:
    """Raise a friendly error if a hosted NIM is selected but no key is set."""
    s = settings or get_settings()
    if s.mode == "mock" or s.is_local:
        return
    if not s.api_key or s.api_key.startswith("nvapi-xxxx"):
        raise MissingAPIKey(
            "NVIDIA_API_KEY is not set. Put it in .env (get one at https://build.nvidia.com), "
            "or set NIM_BASE_URL for a local NIM, or LLM_MODE=mock to play offline."
        )


def load_streamlit_secrets() -> None:
    """Copy settings from Streamlit secrets (Cloud "Secrets" box or a local, git-ignored
    .streamlit/secrets.toml) into environment variables, without overriding .env values.
    Safe to call outside Streamlit (does nothing)."""
    try:
        import streamlit as st
        secrets = dict(st.secrets)
    except Exception:
        return
    for name in ("NVIDIA_API_KEY", "NIM_BASE_URL", "LLM_MODE", "PLAYER_MODEL", "COACH_MODEL", "STRUCTURED_MODE"):
        value = secrets.get(name)
        if value and not os.getenv(name):
            os.environ[name] = str(value)


def make_chat_model(model: str | None = None, temperature: float = 0.0, max_tokens: int = 512,
                    api_key: str | None = None, **kwargs):
    """Return a ChatNVIDIA chat model.

    temperature=0 "forces determinism (picks the highest-probability token)";
    raise it for creative jobs such as commentary.
    ``api_key`` overrides the environment (e.g. a key typed into the app for one session).
    """
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    s = get_settings()
    if api_key:
        s = LLMSettings(mode="nim", api_key=api_key.strip(), base_url=s.base_url, player_model=s.player_model,
                        coach_model=s.coach_model, structured_mode=s.structured_mode)
    if s.mode == "mock":
        raise MissingAPIKey("LLM_MODE=mock is set, but this feature needs a real model. "
                            "Set LLM_MODE=nim and NVIDIA_API_KEY (or NIM_BASE_URL) in .env.")
    check_ready(s)
    # newer langchain-nvidia-ai-endpoints renamed max_tokens -> max_completion_tokens
    import inspect

    token_arg = ("max_completion_tokens"
                 if "max_completion_tokens" in inspect.signature(ChatNVIDIA.__init__).parameters else "max_tokens")
    params = dict(model=model or s.player_model, temperature=temperature, **{token_arg: max_tokens}, **kwargs)
    if s.is_local:
        params["base_url"] = s.base_url
        params["api_key"] = s.api_key or "an_arbitrary_string"  # local NIMs ignore the key
    else:
        params["api_key"] = s.api_key
    return ChatNVIDIA(**params)


def make_openai_client():
    """Raw OpenAI SDK client pointed at the NIM (hosted or local)."""
    from openai import OpenAI

    s = get_settings()
    check_ready(s)
    return OpenAI(base_url=s.base_url or HOSTED_BASE_URL, api_key=s.api_key or "an_arbitrary_string")


def hello_nim(prompt: str = "In one sentence, what is a hat trick in ice hockey?", model: str | None = None) -> str:
    """'Hello World' with the raw OpenAI chat-completions payload."""
    client = make_openai_client()
    response = client.chat.completions.create(
        model=model or get_settings().player_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=120,
    )
    return response.choices[0].message.content
