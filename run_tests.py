"""Runs the 6 questions from the brief plus 3 extra 'trap' questions, and saves
every answer (rendered text + raw JSON) to results/answers.md.

    python run_tests.py
"""

import json
from datetime import datetime

from dotenv import load_dotenv

from memory import RESULTS_DIR, Assistant, render

load_dotenv()

REQUIRED = [
    "Which sound vendor did we use for the Jaipur event, and what did it cost?",
    "What is our policy on advance payments to new vendors?",
    "A client wants a 300-person offsite in Goa in monsoon. What did we learn last time that we should tell them?",
    "Who is the best photographer we have worked with in Hyderabad?",
    "What is the current day rate for Stagecraft Lights?",
    "Find our past work for a pharma client launch.",
]

# Extra checks I added: each one tries to make the system fail in a specific way.
EXTRA = [
    # general knowledge the model knows, but our documents don't -> must refuse
    "What is the capital of France?",
    # rate sheet has a day rate, but no document says what we actually paid -> must not invent a total
    "How much did we pay Royal Rajputana Tents for the Jaipur stage?",
    # three rules apply at once (new vendor 20% cap, Finance Controller over ₹50,000, no cash)
    "Can I pay a new vendor an advance of ₹80,000 in cash?",
]


def main():
    assistant = Assistant()
    RESULTS_DIR.mkdir(exist_ok=True)
    lines = [f"# Test run: {datetime.now():%Y-%m-%d %H:%M}",
             f"Today's date used by the system: {assistant.today}", ""]
    for section, questions in (("Required questions", REQUIRED), ("Extra trap questions", EXTRA)):
        lines += [f"## {section}", ""]
        for n, q in enumerate(questions, 1):
            result = assistant.ask(q)
            text = render(q, result, assistant.docs)
            print(text, "\n" + "-" * 70)
            lines += [f"### {n}. {q}", "", "```text", text, "```", "",
                      "<details><summary>Raw JSON</summary>", "", "```json",
                      json.dumps(result, ensure_ascii=False, indent=2), "```", "</details>", ""]
    out = RESULTS_DIR / "answers.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
