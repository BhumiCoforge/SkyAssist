"""Evaluation for the intent router (Phase 6).

Run from the project root:   python evals/run_intent_eval.py

Free and instant: it only runs the keyword rules, no LLM. Messages whose expected intent is null are
follow-ups / keyword-free messages that SHOULD fall through to the LLM (or conversation history);
the rules are correct if they return None for them rather than guessing.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import intent  # noqa: E402

items = json.loads((Path(__file__).parent / "intent_golden.json").read_text(encoding="utf-8"))
correct, wrong, confusion = 0, [], Counter()
for it in items:
    got = intent.classify_by_rules(it["message"])
    if got == it["intent"]:
        correct += 1
    else:
        wrong.append((it, got))
        confusion[(it["intent"], got)] += 1

print(f"Messages: {len(items)}   correct: {correct}   accuracy: {correct / len(items):.1%}\n")
by_label = Counter(i["intent"] for i in items)
for label in [*intent.INTENTS, None]:
    if label in by_label:
        ok = sum(1 for i in items if i["intent"] == label and intent.classify_by_rules(i["message"]) == label)
        print(f"  {str(label):14} {ok}/{by_label[label]}")
if wrong:
    print("\nMistakes:")
    for it, got in wrong:
        print(f"  expected {str(it['intent']):14} got {str(got):14} | {it['message']}")