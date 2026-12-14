"""Shared helpers for the lesson scripts."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hockey_ai.llm_factory import MissingAPIKey, check_ready, get_settings, make_chat_model  # noqa: E402

SAMPLE = json.loads((ROOT / "data" / "sample_game_state.json").read_text(encoding="utf-8"))
SAMPLE_STATE: dict = SAMPLE["state"]
SAMPLE_EVENTS: list = SAMPLE["events"]


def parse_args(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--dry-run", action="store_true",
                    help="print prompts / payloads / schemas without calling any model")
    args = ap.parse_args()
    if not args.dry_run:
        s = get_settings()
        if s.mode == "mock":
            print("LLM_MODE=mock is set: lessons need a real model. Showing the dry run instead.\n")
            args.dry_run = True
        else:
            try:
                check_ready(s)
            except MissingAPIKey as e:
                print(f"{e}\nRunning in --dry-run mode instead.\n")
                args.dry_run = True
    return args


def llm(temperature: float = 0.0, model: str | None = None, max_tokens: int = 400):
    return make_chat_model(model, temperature=temperature, max_tokens=max_tokens)


def coach_llm(temperature: float = 0.2):
    return make_chat_model(get_settings().coach_model, temperature=temperature, max_tokens=700)


def header(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


@contextmanager
def timer(label: str):
    t0 = time.perf_counter()
    yield
    print(f"   [{label}: {(time.perf_counter() - t0) * 1000:.0f} ms]")


def show_messages(messages) -> None:
    for m in messages:
        role = getattr(m, "type", "?").upper()
        print(f"--- {role} ---\n{m.content}")


os.environ.setdefault("PYTHONIOENCODING", "utf-8")
