"""Game server: physics, puck mechanics, game flow and the REST API."""

import math

import pytest
from fastapi.testclient import TestClient

from rink import api
from rink.config import CONFIG
from rink.physics import PhysicsEngine
from rink.state import Phase, StateManager

DT = 1 / 60


def make_game(players=(("Red", "Center"), ("Blue", "Goalie"))):
    sm = StateManager(seed=1)
    ph = PhysicsEngine(sm)
    for team, pos in players:
        sm.apply_action(team, pos, {"dx": 0, "dy": 0}, agent_name=f"{team}{pos}")
    sm.start_game()
    return sm, ph


def give_puck(sm, key, x, y):
    p = sm.state.players[key]
    p.x, p.y = x, y
    sm.state.puck.carrier = key
    sm.state.puck.x, sm.state.puck.y = x + 10, y


def run(ph, ticks):
    for _ in range(ticks):
        ph.tick(DT)


def test_shot_into_empty_net_scores_and_logs_goal():
    sm, ph = make_game(players=(("Red", "Center"),))
    give_puck(sm, "Red_Center", 900, 300)
    res = sm.apply_action("Red", "Center", None, action="shoot", shot_target="middle", power=1.0)
    assert res["result"].startswith("shot")
    run(ph, 60)
    assert sm.state.score["Red"] == 1
    assert sm.state.phase == Phase.GOAL
    goal = [e for e in sm.state.events if e.type == "goal"][0]
    assert goal.team == "Red" and "RedCenter" in goal.player
    assert sm.state.players["Red_Center"].stats["goals"] == 1


def test_goalie_saves_hard_shot_no_tunnelling():
    sm, ph = make_game()
    give_puck(sm, "Red_Center", 950, 300)
    sm.apply_action("Red", "Center", None, action="shoot", shot_target="top", power=1.0)
    run(ph, 40)
    assert sm.state.score["Red"] == 0
    assert sm.state.puck.carrier == "Blue_Goalie"
    assert sm.state.players["Blue_Goalie"].stats["saves"] == 1


def test_puck_stays_inside_rounded_boards():
    sm, ph = make_game(players=(("Red", "Center"),))
    puck = sm.state.puck
    puck.x, puck.y, puck.vx, puck.vy = 60, 60, -25, -25  # into the top-left corner
    for _ in range(200):
        ph.tick(DT)
        R = CONFIG.CORNER_RADIUS
        if puck.x < R and puck.y < R:
            assert math.hypot(puck.x - R, puck.y - R) <= R + 0.5
        assert 0 <= puck.x <= CONFIG.WIDTH and 0 <= puck.y <= CONFIG.HEIGHT


def test_pass_reaches_teammate():
    sm, ph = make_game(players=(("Red", "Center"), ("Red", "Wing")))
    give_puck(sm, "Red_Center", 500, 300)
    wing = sm.state.players["Red_Wing"]
    wing.x, wing.y = 650, 200
    res = sm.apply_action("Red", "Center", None, action="pass", pass_to="Wing")
    assert res["result"] == "pass to Wing"
    run(ph, 90)
    assert sm.state.puck.carrier == "Red_Wing"


def test_pass_without_puck_is_rejected():
    sm, _ = make_game(players=(("Red", "Center"), ("Red", "Wing")))
    res = sm.apply_action("Red", "Wing", None, action="pass", pass_to="Center")
    assert "do not have the puck" in res["result"]


def test_check_knocks_puck_loose_and_counts():
    sm, ph = make_game(players=(("Red", "Center"), ("Blue", "Defense")))
    give_puck(sm, "Red_Center", 600, 300)
    d = sm.state.players["Blue_Defense"]
    d.x, d.y = 620, 310
    res = sm.apply_action("Blue", "Defense", None, action="check")
    assert res["result"].startswith("check landed")
    assert sm.state.puck.carrier is None
    assert d.stats["hits"] == 1
    assert sm.state.players["Red_Center"].stats["turnovers"] == 1


def test_skate_to_arrives_and_stops():
    sm, ph = make_game(players=(("Red", "Defense"),))
    sm.apply_action("Red", "Defense", None, skate_to={"x": 300, "y": 200})
    run(ph, 120)
    p = sm.state.players["Red_Defense"]
    assert math.hypot(p.x - 300, p.y - 200) < 8
    assert math.hypot(p.vx, p.vy) < 0.6


def test_goalie_is_kept_in_own_end():
    sm, ph = make_game(players=(("Red", "Goalie"),))
    sm.apply_action("Red", "Goalie", None, skate_to={"x": 1000, "y": 300})
    run(ph, 300)
    assert sm.state.players["Red_Goalie"].x < CONFIG.BLUE_LINE_LEFT


def test_periods_intermission_and_final():
    sm, ph = make_game(players=(("Red", "Center"),))
    for period in range(1, CONFIG.PERIODS + 1):
        assert sm.state.period == period
        sm.state.clock = 0.01
        ph.tick(DT)
        if period < CONFIG.PERIODS:
            assert sm.state.phase == Phase.INTERMISSION
            sm.state.pause_remaining = 0.001
            ph.tick(DT)
            assert sm.state.phase == Phase.PLAYING
    assert sm.state.phase == Phase.FINAL
    assert any(e.type == "game_end" for e in sm.state.events)


def test_waiting_lobby_allows_skating_but_not_shooting():
    sm = StateManager()
    ph = PhysicsEngine(sm)
    res = sm.apply_action("Red", "Center", None, action="shoot", skate_to={"x": 560, "y": 200})
    assert "ignored" in res["result"]
    run(ph, 60)
    assert sm.state.players["Red_Center"].y < 300  # warm-up skating works


# ------------------------------------------------------------------ API
@pytest.fixture()
def client():
    api.state_manager = StateManager()
    return TestClient(api.app)


def test_api_state_action_events_and_control(client):
    r = client.post("/api/action", json={"team": "Red", "position": "Center",
                                         "skate_to": {"x": 620, "y": 280}, "agent_name": "Moose"})
    assert r.status_code == 200 and r.json()["player"] == "Red_Center"
    state = client.get("/api/state").json()
    assert state["match_state"] == "Waiting"
    assert state["players"]["Red_Center"]["name"] == "Moose (Center)"
    assert client.post("/api/control/start").json()["started"] is True
    events = client.get("/api/events").json()["events"]
    assert [e["type"] for e in events[:2]] == ["period_start", "faceoff"]
    assert client.get("/api/events", params={"since": events[-1]["idx"]}).json()["events"] == []


def test_api_validation(client):
    assert client.post("/api/action", json={"team": "Green", "position": "Center"}).status_code == 400
    assert client.post("/api/action", json={"team": "Red", "position": "Striker"}).status_code == 400
    bad = client.post("/api/action", json={"team": "Red", "position": "Center", "action": "dance"})
    assert bad.status_code == 422


def test_api_scoreboard_pages(client):
    client.post("/api/action", json={"team": "Blue", "position": "Goalie"})
    sb = client.get("/api/scoreboard").json()
    assert "Blue_Goalie" in sb["players"]
    md = client.get("/api/scoreboard/download")
    assert md.status_code == 200 and "# Agentic Hockey" in md.text
    assert "<canvas" in client.get("/rink").text
    assert "Scoreboard" in client.get("/scoreboard").text
    assert client.get("/api/rink").json()["width"] == CONFIG.WIDTH


def test_renderer_draws_a_frame(tmp_path):
    from rink.renderer import Renderer
    sm, _ = make_game(players=(("Red", "Center"), ("Blue", "Goalie")))
    out = tmp_path / "frame.png"
    Renderer(sm, "127.0.0.1").save_screenshot(str(out))
    assert out.exists() and out.stat().st_size > 5000


def test_goal_off_an_opponent_credits_scoring_teams_last_player():
    sm, ph = make_game(players=(("Red", "Wing"), ("Blue", "Defense")))
    wing = sm.state.players["Red_Wing"]
    give_puck(sm, "Red_Wing", 980, 300)
    sm.apply_action("Red", "Wing", None, action="pass", pass_to="Center")  # no Center: dumped toward the net
    # pretend a Blue defender deflected it last, straight into his own net
    puck = sm.state.puck
    puck.x, puck.y, puck.vx, puck.vy = 1100, 300, 6, 0
    puck.last_touch, puck.last_touch_team = "Blue_Defense", "Blue"
    run(ph, 10)
    assert sm.state.score["Red"] == 1
    assert wing.stats["goals"] == 1


def test_svg_rink_draws_players_and_escapes_names():
    from hockey_ai.svg_rink import render_svg
    sm, _ = make_game(players=(("Red", "Center"), ("Blue", "Goalie")))
    sm.state.players["Red_Center"].display_name = "<b>Moose</b>"
    svg = render_svg(sm.read_snapshot(), banner="GOAL RED!")
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "&lt;b&gt;Moose&lt;/b&gt;" in svg and "<b>Moose" not in svg
    assert "GOAL RED!" in svg
