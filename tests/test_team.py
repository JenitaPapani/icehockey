"""Team orchestrator (with a stub rink client) and the rate limiter."""

import threading

from hockey_ai.chains import build_decision_chain
from hockey_ai.coach_agent import Coach
from player.agent_loop import AgentLoop
from team.orchestrator import RateLimiter, TeamOrchestrator, TeamSettings
from test_hockey_ai import STATE


class StubClient:
    def __init__(self, state):
        self.state = state
        self.sent = []

    def get_state(self):
        return self.state

    def get_events(self, since=0):
        return []

    def send_action(self, team, position, action, agent_name=""):
        self.sent.append((team, position, action))
        return {"status": "ok", "result": "skating"}


def make_orch(state):
    client = StubClient(state)
    orch = TeamOrchestrator(client, build_decision_chain(mock=True),
                            Coach("Red", lambda: state, lambda: [], mock=True),
                            TeamSettings(team="Red"), uses_llm=False)
    return orch, client


def test_players_step_sends_four_actions():
    orch, client = make_orch(STATE)
    orch.players_step(STATE)
    assert [p for _, p, _ in client.sent] == ["Goalie", "Defense", "Center", "Wing"]
    assert orch.debug["Center"].action.action == "shoot"
    assert len(orch.histories["Center"]) == 1


def test_no_llm_outside_live_play():
    waiting = {**STATE, "match_state": "Waiting"}
    orch, client = make_orch(waiting)
    orch.players_step(waiting)
    assert all(a.action == "skate" for _, _, a in client.sent)
    assert all(len(h) == 0 for h in orch.histories.values())


def test_coach_instruction_reaches_players():
    orch, _ = make_orch(STATE)
    orch.plan = orch.coach.think().plan
    orch.plan_time = __import__("time").time()
    assert orch.coach_instruction("Wing").startswith("[")


def test_rate_limiter_blocks_when_budget_used():
    rl = RateLimiter(rpm=4)
    assert rl.acquire(4)
    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    assert rl.acquire(1, stop) is False  # had to wait, then got stopped
    assert rl.used_last_minute() == 4


def test_single_agent_loop_step():
    client = StubClient(STATE)
    seen = []
    loop = AgentLoop(client, build_decision_chain(mock=True), "Red", "Center", on_iteration=seen.append)
    res = loop.step()
    assert res.action.action == "shoot" and res.server_result == "skating"
    assert len(loop.history) == 1 and "RULE-BASED HINT" in res.situation
