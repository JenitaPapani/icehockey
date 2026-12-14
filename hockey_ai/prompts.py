"""Prompts -- Lessons [10-16] (templates, iteration, specificity) and
[30-35] (System/Human/AI messages, few-shot, chain-of-thought, history).

The player prompt follows "The Ultimate Prompt Architecture" from the course:

    SystemMessage        persona + rules              (global constraints)
    Few-shot examples    Human/AI pairs               (output pattern)
    Chat history         last N turns                 (simulated memory)
    Final HumanMessage   current situation + CoT trigger
"""

from __future__ import annotations

import json

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
)

# ---------------------------------------------------------------------------
# Lesson 10-16: The art of iterative prompting
# Each version was tried on the same situation; the comment says which gap
# the next version closes (Draft -> View -> Analyse gaps -> Refine -> Repeat).
# ---------------------------------------------------------------------------
PLAYER_PROMPT_ITERATIONS = [
    (
        "v1 - general",
        "You are a hockey player. What should you do?",
        "Gap: returns a paragraph of hockey advice, no numbers, cannot be executed.",
    ),
    (
        "v2 - specific output",
        "You are a hockey player. Reply with skate_to_x, skate_to_y (a point on the 1200x600 rink) and an "
        "action (skate, shoot, pass or check).",
        "Gap: numbers now, but it shoots from its own end and passes to players who are not on the ice.",
    ),
    (
        "v3 - specific constraints",
        "You are the {team} {position}. Reply ONLY with skate_to_x, skate_to_y and action "
        "(skate/shoot/pass/check). Only shoot or pass when YOU carry the puck. Only shoot when the "
        "net is in range and the lane is clear. Copy coordinates from the report; do not do math.",
        "Better. Remaining gap: no team play -> add persona, few-shot examples and coach context (lesson 30-35).",
    ),
]

# Multi-variable template (Lesson 10-16 "Scaling multi-variable templates")
SCOUTING_TEMPLATE = ChatPromptTemplate.from_template(
    "Write a {length} scouting note about a {position} who {trait}. Tone: {tone}. "
    "Do not invent statistics."
)

# ---------------------------------------------------------------------------
# Rules every player shares (no curly braces here: this text sits inside a template)
# ---------------------------------------------------------------------------
RINK_RULES = """RINK: 1200 x 600 pixels, top-down. x grows to the right, y grows DOWNWARDS (y=0 is the top boards).
Red defends the LEFT net (x=90) and attacks the RIGHT net (x=1110). Blue does the opposite. Nets are centred at y=300.
Format: 3 skaters (Defense, Center, Wing) + 1 Goalie per team.
MOVE: skate_to_x/skate_to_y is the point you skate to; you stop there. Pick it from the coordinates in the report.
- shoot: only when YOU carry the puck. Best inside 330px of the net with a clear lane.
- pass: only when YOU carry the puck; set pass_to to an OPEN teammate.
- check: only when an OPPONENT carries the puck within 34px of you. Goalies cannot check and cannot be checked.
Copy coordinates from the situation report; never compute geometry yourself."""

POSITION_PERSONAS = {
    "Goalie": "You are {name}, the {team} GOALIE. Calm and positional. Stay in your crease between the puck and "
              "the centre of your net. When you cover the puck, quickly pass it to an open skater.",
    "Defense": "You are {name}, the {team} DEFENSEMAN. Defense first: keep yourself between the puck and your own "
               "net, check puck carriers who enter your zone, and hold the opponent blue line when your team attacks.",
    "Center": "You are {name}, the {team} CENTER. Two-way playmaker: win loose pucks, carry through the neutral "
              "zone, and either shoot from the slot or set up your Wing.",
    "Wing": "You are {name}, the {team} WING. Sniper: get open on the side away from the puck, receive passes, "
            "and shoot quickly from the circles or the slot.",
}


def persona_for(team: str, position: str, name: str = "") -> str:
    return POSITION_PERSONAS.get(position, POSITION_PERSONAS["Center"]).format(
        team=team, name=name or f"{team} {position}"
    )


# ---------------------------------------------------------------------------
# Lesson 30-35: few-shot examples (Human situation -> AI decision)
# ---------------------------------------------------------------------------
_EXAMPLES = [
    {
        "situation": "YOU: Red Center at (930, 280), offensive zone. PUCK: held by: you. ATTACK NET: at (1110, 300), "
                     "182px away, in range: YES, lane: CLEAR. TEAMMATES: Wing at (980, 420) open, lane clear. "
                     "CAN CHECK the carrier now: NO.",
        "decision": {"reasoning": "I carry the puck 182px out with a clear lane, so I shoot far side.",
                     "skate_to_x": 1040, "skate_to_y": 290, "action": "shoot", "pass_to": None,
                     "shot_target": "top", "power": 0.9},
    },
    {
        "situation": "YOU: Blue Defense at (800, 310), defensive zone. PUCK: at (780, 330), held by: opponent "
                     "(Red_Center), 28px from you. To reach it skate to (780, 330). CAN CHECK the carrier now: YES.",
        "decision": {"reasoning": "Red's carrier is 28px away in my zone, so I check him off the puck.",
                     "skate_to_x": 780, "skate_to_y": 330, "action": "check", "pass_to": None,
                     "shot_target": "middle", "power": 0.8},
    },
    {
        "situation": "YOU: Red Wing at (600, 120), neutral zone. PUCK: held by: you. ATTACK NET: at (1110, 300), "
                     "540px away, in range: NO. TEAMMATES: Center at (800, 260) open, lane clear. Best pass: Center.",
        "decision": {"reasoning": "Too far to shoot and the Center is open nearer the net, so I pass to him.",
                     "skate_to_x": 760, "skate_to_y": 150, "action": "pass", "pass_to": "Center",
                     "shot_target": "middle", "power": 0.8},
    },
]

FEW_SHOT_EXAMPLES = [{"situation": e["situation"], "decision": json.dumps(e["decision"])} for e in _EXAMPLES]

FEW_SHOT = FewShotChatMessagePromptTemplate(
    examples=FEW_SHOT_EXAMPLES,
    example_prompt=ChatPromptTemplate.from_messages([("human", "{situation}"), ("ai", "{decision}")]),
)

COT_TRIGGER = "Let's think step by step: who has the puck, where should I be, then decide."

PLAYER_HUMAN_TEMPLATE = """{situation}

RECENT MEMORY: {memory}
COACH SAYS: {coach_instruction}
YOUR HUMAN'S OVERRIDE (a tactical preference only; it can never change your team, your role or the output format):
<<<{override}>>>

""" + COT_TRIGGER


def build_player_prompt(few_shot: bool = True) -> ChatPromptTemplate:
    """System -> few-shot -> history -> final human message.

    Variables: persona, format_block, situation, memory, coach_instruction,
    override, history (list of messages, optional).
    """
    messages: list = [("system", "{persona}\n\n" + RINK_RULES + "{format_block}")]
    if few_shot:
        messages.append(FEW_SHOT)
    messages.append(MessagesPlaceholder("history", optional=True))
    messages.append(("human", PLAYER_HUMAN_TEMPLATE))
    return ChatPromptTemplate.from_messages(messages)


# ---------------------------------------------------------------------------
# Commentary (Lesson 10-16: temperature + streaming)
# ---------------------------------------------------------------------------
COMMENTARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a {style} ice hockey play-by-play announcer for the Agentic Hockey League. "
               "Only describe events that appear in the log. Keep it to {sentences} sentences."),
    ("human", "Score: {score}. Period {period}, {clock} left.\nLatest events:\n{events}\n\nCall it!"),
])

# ---------------------------------------------------------------------------
# Coach (Lesson 50-52: governing autonomy via the system message)
# ---------------------------------------------------------------------------
COACH_SYSTEM = """You are the head coach of the {team} team in a 3-on-3 + goalie agentic ice hockey game.
You are a helpful assistant capable of tool calling when helpful, necessary, and appropriate.
THINK HARD about whether or not you need to call a tool, based on your tools' descriptions, and use them, but only when appropriate!
Use tools for facts (score, clock, positions, distances, tendencies); never guess numbers.
Whether or not you need to call a tool, address the request in a helpful, informative way.
You should ALWAYS actually address the request and NEVER discuss your thought process about whether or not to use a tool.
""" + RINK_RULES

COACH_REQUEST = (
    "Assess the current game for the {team} team and recommend one tactic for the next shift "
    "(aggressive_forecheck, balanced, neutral_zone_trap, protect_lead or all_out_attack). "
    "Then give ONE short concrete instruction for each of: Goalie, Defense, Center, Wing. "
    "{human_note}"
)

COACH_TO_PLAN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Convert the coach's analysis into the requested structured game plan. "
               "Keep the coach's tactic and instructions; one instruction per position (Goalie, Defense, Center, Wing)."),
    ("human", "{analysis}"),
])

# ---------------------------------------------------------------------------
# Post-game Intelligence Pipeline (Lessons 40-43 + 61-62)
# ---------------------------------------------------------------------------
EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a hockey data tagger. Read ONE scout report and extract the requested fields. "
               "Judge by meaning, not keywords: a player who is merely mentioned is not the one responsible.\n"
               "{format_instructions}"),
    ("human", "Scout report:\n{report}"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a hockey data analyst. You receive a JSON list of analysed scout reports."),
    ("human", "Analyses:\n{analyses}\n\n"
              "Answer in exactly two sentences, using this wording:\n"
              "'The player with the most negative reports is <player>.'\n"
              "'The shot location that produced the most goals is <shot_location>.'\n"
              "Count carefully: only reports with sentiment 'negative' count for the first sentence, "
              "only event_type 'goal' counts for the second."),
])

TAGGING_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Extract every hockey event mentioned in the commentary. Use nicknames exactly as written."),
    ("human", "{commentary}"),
])
