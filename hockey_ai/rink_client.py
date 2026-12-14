"""Tiny HTTP client for The Rink API (used by the player and team apps)."""

from __future__ import annotations

import requests

from hockey_ai.schemas import HockeyAction


class RinkClient:
    def __init__(self, host: str = "localhost", port: int = 8000, timeout: float = 4.0) -> None:
        self.base = f"http://{host.strip()}:{int(port)}"
        self.timeout = timeout
        self.session = requests.Session()

    def get_state(self) -> dict:
        r = self.session.get(f"{self.base}/api/state", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def get_events(self, since: int = 0) -> list[dict]:
        r = self.session.get(f"{self.base}/api/events", params={"since": since}, timeout=self.timeout)
        r.raise_for_status()
        return r.json().get("events", [])

    def send_action(self, team: str, position: str, action: HockeyAction, agent_name: str = "") -> dict:
        payload = action.to_api_payload(team, position, agent_name)
        r = self.session.post(f"{self.base}/api/action", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def start(self) -> dict:
        return self.session.post(f"{self.base}/api/control/start", timeout=self.timeout).json()

    def game_summary(self, previous: bool = False) -> dict:
        r = self.session.get(f"{self.base}/api/game_summary", params={"previous": previous}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()
