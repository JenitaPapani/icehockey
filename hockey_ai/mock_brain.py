"""Offline brains for ``LLM_MODE=mock`` (no API key needed).

They plug into exactly the same LCEL chains as the real models, which also
illustrates the assessment's lesson: a mock chain *runs*, but it only passes
the checkpoint if it really understands the data.
"""

from __future__ import annotations

from hockey_ai.schemas import CoachPlan, HockeyAction, PlayerInstruction


def rule_based_action(report: dict) -> HockeyAction:
    """Turn the rink_math suggestion into a HockeyAction."""
    s = report.get("suggestion", {})
    return HockeyAction(
        reasoning="[mock] " + s.get("why", "rule-based move"),
        skate_to_x=s.get("skate_to_x"),
        skate_to_y=s.get("skate_to_y"),
        action=s.get("action", "skate"),
        pass_to=s.get("pass_to"),
        shot_target=s.get("shot_target", "middle"),
        power=s.get("power", 0.8),
    )


def mock_coach_plan(state: dict, team: str) -> CoachPlan:
    score = state.get("score", {})
    opp = "Blue" if team == "Red" else "Red"
    diff = score.get(team, 0) - score.get(opp, 0)
    late = state.get("period", 1) >= 3 and float(state.get("clock", 60)) < 25
    if diff > 0 and late:
        tactic = "protect_lead"
    elif diff < 0 and late:
        tactic = "all_out_attack"
    elif diff < 0:
        tactic = "aggressive_forecheck"
    else:
        tactic = "balanced"
    text = {
        "protect_lead": ("Stay home and square to the shooter.", "Stay between the puck and our net.",
                         "Chip pucks out, no risky passes.", "Clear the zone and get it deep."),
        "all_out_attack": ("Move the puck up quickly.", "Pinch at the blue line.",
                           "Crash the net for rebounds.", "Shoot from anywhere in the zone."),
        "aggressive_forecheck": ("Play the puck to open skaters fast.", "Hold the blue line.",
                                 "Pressure their Defense behind the net.", "Hunt loose pucks and shoot."),
        "balanced": ("Stay square, cover rebounds.", "Protect the slot.",
                     "Win loose pucks, look for the Wing.", "Get open on the weak side."),
    }[tactic]
    return CoachPlan(
        assessment=f"[mock coach] Score {score.get(team, 0)}-{score.get(opp, 0)} for {team}. Choosing {tactic}.",
        tactic=tactic,
        instructions=[PlayerInstruction(position=p, instruction=t)
                      for p, t in zip(("Goalie", "Defense", "Center", "Wing"), text)],
    )
