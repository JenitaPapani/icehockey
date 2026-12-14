"""Lesson [30-35] Prompting with Messages - with hockey.

System / Human / AI messages, scripted dialogue, few-shot, chain-of-thought,
simulated memory and the "ultimate prompt architecture".

    python lessons/l3_message_prompting.py [--dry-run]
"""

from _common import SAMPLE_STATE, header, llm, parse_args, show_messages

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

from hockey_ai.chains import preview_messages
from hockey_ai.memory import ChatHistory

args = parse_args(__doc__)
model = None if args.dry_run else llm(temperature=0.0)


def ask(messages):
    show_messages(messages)
    if not args.dry_run:
        print(f"--- MODEL REPLY ---\n{model.invoke(messages).content.strip()}")


# 1 ---------------------------------------------------------------------------
header("1. From text strings to cast members: System, Human and AI messages")
ask([SystemMessage(content="You are Sam, a grumpy old-time hockey coach. You always complain about modern hockey."),
     HumanMessage(content="What's your name and what do you think of analytics?")])

# 2 ---------------------------------------------------------------------------
header("2. Scripting the dialogue: we can pre-fill AI messages")
ask([HumanMessage(content="Coach, we lost 5-1."),
     AIMessage(content="Five goals against? Our defense skated like they were on sand."),
     HumanMessage(content="What should we change for tomorrow?")])

# 3 ---------------------------------------------------------------------------
header("3. Leading by example: few-shot prompting (no instructions at all)")
examples = [
    {"input": "biscuit", "output": "puck"},
    {"input": "barn", "output": "arena"},
    {"input": "apple", "output": "assist"},
]
few_shot = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")]),
)
zero = ChatPromptTemplate.from_messages([("human", "{input}")])
fs = ChatPromptTemplate.from_messages([few_shot, ("human", "{input}")])
print("Zero-shot payload:"); show_messages(zero.invoke({"input": "sauce"}).to_messages())
print("\nFew-shot payload:"); show_messages(fs.invoke({"input": "sauce"}).to_messages())
if not args.dry_run:
    print("\nzero-shot ->", model.invoke(zero.invoke({"input": "sauce"})).content.strip()[:200])
    print("few-shot  ->", model.invoke(fs.invoke({"input": "sauce"})).content.strip()[:200], "(expected: pass)")

# 4 ---------------------------------------------------------------------------
header("4. Chain-of-thought: forcing step-by-step logic")
problem = ("Our goalie faced 37 shots in game 1 and 29 in game 2. He allowed 4 and 1 goals. "
           "What is his save percentage over both games, to three decimals?")
print("Problem:", problem, "\n(correct: 61/66 = 0.924)")
if not args.dry_run:
    print("Direct  ->", model.invoke(problem + " Answer with the number only.").content.strip())
    print("CoT     ->", model.invoke(problem + " Let's think step by step.").content.strip()[-300:])

# 5 ---------------------------------------------------------------------------
header("5. The challenge of statelessness and simulated memory")
turn1 = "Our wing Sparky scored twice tonight, both from the left circle."
turn2 = "Where did he score from?"
if args.dry_run:
    print(f"Turn 1: {turn1}\nTurn 2: {turn2}  <- without history the model has no idea who 'he' is")
else:
    a1 = model.invoke(turn1).content
    print("No memory  ->", model.invoke(turn2).content.strip()[:200])
    history = ChatHistory(max_turns=3)
    history.add(turn1, a1)
    print("With memory->", model.invoke(history.messages() + [HumanMessage(content=turn2)]).content.strip()[:200])

# 6 ---------------------------------------------------------------------------
header("6. The ultimate prompt architecture: the real player prompt")
history = ChatHistory(2)
history.add("P1 0:47 | puck: loose | me (700,250) | net 420px", '{"skate_to_x": 760, "skate_to_y": 240, "action": "skate"}')
msgs = preview_messages({"state": SAMPLE_STATE, "team": "Red", "position": "Center", "name": "Moose",
                         "coach_instruction": "[aggressive_forecheck] Crash the net for rebounds.",
                         "override": "shoot more", "memory": "skate -> closing on the puck",
                         "history": history.messages()})
print("System -> few-shot pairs -> chat history -> final human (with the CoT trigger):\n")
show_messages(msgs)
