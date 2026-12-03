"""Stretch task: turn a client brief into a one-page pitch outline built on our past work.

    python pitch.py "A pharma company is launching a new diabetes drug and wants a launch event
                     for 200 doctors in Bengaluru in February."

How it works:
  1. Search several times, once for the whole brief and once per angle (industry, audience,
     city, vendors), and merge the results, so one strong keyword can't crowd out the rest.
  2. One LLM call writes the outline, using only those sources, with quotes for every
     past-event fact it relies on.
  3. The same quote checker as the Q&A verifies every quote; a list of gaps is printed.
"""

import json
import sys

from dotenv import load_dotenv

from memory import RESULTS_DIR, Assistant, call_llm, format_sources, parse_json, verify

load_dotenv()

DEFAULT_BRIEF = ("A pharma company is launching a new diabetes drug and wants a launch event "
                 "for 200 doctors in Bengaluru in February.")

PITCH_PROMPT = """You help an events company draft pitches. Today's date is {today}.
Using ONLY the SOURCES (our past events, policies and rates), draft a one-page pitch outline
for the CLIENT BRIEF.

Rules:
- Every past-event fact, lesson or vendor you use must have a claim: doc_id + an exact quote
  (max 25 words, copied character-for-character).
- Creative ideas of your own are allowed, but label them "new idea" and give no quote for them.
- Point out where our past work does NOT match the brief (different city, different
  specialty, different month, missing vendors) and list those under "gaps".
- No prices unless a source gives them, and then add their date.

Reply with ONLY JSON:
{{
  "title": "...",
  "sections": [{{"heading": "...", "points": ["..."], "draws_on": ["DOC-n"]}}],
  "claims": [{{"doc_id": "DOC-n", "quote": "..."}}],
  "gaps": ["..."]
}}"""


def main():
    brief = " ".join(sys.argv[1:]) or DEFAULT_BRIEF
    assistant = Assistant()

    # 1. several searches, merged without duplicates, best matches first
    angles = [brief, "pharma doctors launch compliance medical-legal approvals",
              "doctors clinic hours agenda symposium", "Bengaluru vendors", "lighting photography vendor rates"]
    chunks, seen = [], set()
    for query in angles:
        for chunk in assistant.retriever.search(query, k=4):
            if id(chunk) not in seen:
                seen.add(id(chunk))
                chunks.append(chunk)

    # 2. one LLM call
    system = PITCH_PROMPT.format(today=assistant.today.isoformat())
    user = f"SOURCES:\n{format_sources(chunks)}\n\nCLIENT BRIEF: {brief}"
    outline = parse_json(call_llm(system, user))

    # 3. check the quotes
    outline = verify(outline, assistant.docs)

    lines = [f"# {outline.get('title', 'Pitch outline')}", "", f"Brief: {brief}", ""]
    for s in outline.get("sections", []):
        lines += [f"## {s['heading']}"] + [f"- {p}" for p in s.get("points", [])]
        if s.get("draws_on"):
            lines.append(f"_Draws on: {', '.join(s['draws_on'])}_")
        lines.append("")
    lines += ["## Evidence used"] + [
        f'- [{c["doc_id"]}] "{c["quote"]}" ({"verified" if c["verified"] else "NOT FOUND - remove"})'
        for c in outline.get("claims", [])]
    lines += ["", "## Gaps to fix before pitching"] + [f"- {g}" for g in outline.get("gaps", [])]

    text = "\n".join(lines)
    print(text)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "pitch_outline.md").write_text(text, encoding="utf-8")
    (RESULTS_DIR / "pitch_outline.json").write_text(json.dumps(outline, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
