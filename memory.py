"""
memory.py - the core of the "company memory" assistant.

Pipeline for one question:
  1. load_documents()  read every file in data/ (header tags + body text)
  2. make_chunks()     cut each document into small searchable pieces
  3. Retriever.search  find the pieces most related to the question (BM25 keyword search)
  4. ask_llm()         send ONLY those pieces to the LLM, ask for JSON with exact quotes
  5. verify()          our own code checks every quote really exists in the cited document
  6. freshness_notes() our own code warns when a number comes from an old document
  7. log_gap()         unanswered questions are saved, so the company sees what knowledge is missing
"""

import csv
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from rank_bm25 import BM25Okapi

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
STALE_AFTER_MONTHS = 12  # a number older than this gets a "please confirm" warning


# ---------------------------------------------------------------- 1. documents

@dataclass
class Document:
    doc_id: str      # e.g. "DOC-3"
    title: str
    as_of: str       # "YYYY-MM": when this information was true
    meta: dict       # all header tags (city, event_type, client_industry, tags...)
    body: str        # the actual text
    path: str


def load_documents(folder=DATA_DIR):
    """Read every .md/.txt file. The block between the two '---' lines holds tags."""
    docs = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix not in (".md", ".txt"):
            continue
        raw = path.read_text(encoding="utf-8")
        meta, body = {}, raw
        if raw.startswith("---"):
            _, header, body = raw.split("---", 2)
            for line in header.strip().splitlines():
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip()
        docs.append(Document(
            doc_id=meta.get("id", path.stem),
            title=meta.get("title", path.stem),
            as_of=meta.get("as_of", "unknown"),
            meta=meta,
            body=body.strip(),
            path=str(path.relative_to(Path(__file__).parent)),
        ))
    return docs


# ---------------------------------------------------------------- 2. chunks

@dataclass
class Chunk:
    doc: Document
    text: str  # what the LLM sees (and what quotes are checked against)


def make_chunks(doc, sentences_per_chunk=3):
    """Tables: one chunk per row, with column names attached so a row makes sense alone.
    Prose: groups of 3 sentences that overlap by 1, so no fact is cut in half."""
    lines = doc.body.splitlines()
    if lines and lines[0].startswith("|"):
        header = [h.strip() for h in lines[0].strip("|").split("|")]
        chunks = []
        for line in lines[2:]:  # skip header row and the |---| row
            cells = [c.strip() for c in line.strip("|").split("|")]
            text = " | ".join(f"{h}: {c}" for h, c in zip(header, cells))
            chunks.append(Chunk(doc, text))
        return chunks

    sentences = re.split(r"(?<=[.!?])\s+", doc.body)
    step = max(1, sentences_per_chunk - 1)
    chunks = []
    for start in range(0, len(sentences), step):
        group = sentences[start:start + sentences_per_chunk]
        chunks.append(Chunk(doc, " ".join(group)))
        if start + sentences_per_chunk >= len(sentences):
            break
    return chunks


# ---------------------------------------------------------------- 3. search

STOPWORDS = set("""a an the of and or to in on for at by with from is are was were be been
what which who whom how when where why do did does we our us you your it its this that these
those there their they them i me my any all can should would could about last time tell find
""".split())


def tokenize(text):
    """Lowercase words, minus filler words, cut to their first 5 letters.
    Cutting is a crude 'stemmer': photographer/photography -> 'photo',
    pharma/pharmaceutical -> 'pharm', lights/lighting -> 'light'."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]
    return [w[:5] for w in words]


class Retriever:
    """BM25 = classic keyword ranking (rare words that match count more).
    Each chunk is indexed together with its document's title and tags, so a
    question about 'pharma' also finds a chunk that only says 'pharmaceutical'."""

    def __init__(self, docs):
        self.chunks = [c for d in docs for c in make_chunks(d)]
        corpus = []
        for c in self.chunks:
            m = c.doc.meta
            if m.get("doc_type") == "rate_sheet":
                # a table row already names its own city and category; document-wide
                # tags would make every row look the same to the search
                searchable = f"{c.doc.title} {c.text}"
            else:
                searchable = " ".join([c.doc.title, m.get("tags", ""), m.get("city", ""),
                                       m.get("event_type", ""), m.get("client_industry", ""), c.text])
            corpus.append(tokenize(searchable.replace("_", " ")))
        self.bm25 = BM25Okapi(corpus)

    def search(self, question, k=6):
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(zip(scores, self.chunks), key=lambda pair: -pair[0])
        return [chunk for score, chunk in ranked[:k] if score > 0]


# ---------------------------------------------------------------- 4. the LLM call

SYSTEM_PROMPT = """You are the internal knowledge assistant of an Indian experiential events company.
You answer ONLY from the SOURCES given in the user message. Today's date is {today}.

Rules:
1. Use only facts written in SOURCES. Never use general knowledge, even if you are sure.
2. Back every fact with a claim: the doc_id plus a SHORT quote (max 25 words) copied
   character-for-character from that source. Do not fix typos or change symbols.
3. If SOURCES do not contain the answer, status = "not_found" and say what is missing.
   If they answer only part of the question, status = "partial" and say which part is missing.
   Never guess, never fill a gap with advice of your own.
4. Every source has a date. If two sources disagree (for example two different rates for
   the same vendor), report both, say which is newer, treat the newer one as the best
   current answer, and add an entry to "conflicts".
5. If a source gives both a quoted/list price and the price we actually paid, give both
   and say which one was actually paid.
6. Words like "best" need evidence (ratings, feedback, comparisons). If there is none,
   say so instead of picking one.
7. The answer is for a busy colleague: 2-6 short sentences, plain words, amounts exactly
   as written in the source.

Reply with ONLY a JSON object, no other text:
{{
  "status": "answered" | "partial" | "not_found",
  "answer": "...",
  "claims": [{{"doc_id": "DOC-n", "quote": "exact words from the source"}}],
  "conflicts": [{{"topic": "...", "details": "...", "newer_source": "DOC-n"}}],
  "missing": "what the documents do not tell us (empty string if nothing)"
}}"""


def format_sources(chunks):
    """Each chunk is labelled with its document id, title and date."""
    return "\n\n".join(
        f"[{c.doc.doc_id}] {c.doc.title} (information as of {c.doc.as_of})\n{c.text}"
        for c in chunks
    )


def get_client():
    """One code path for Gemini, OpenAI, Groq or any OpenAI-compatible API.
    Which one is used depends only on the three settings in .env."""
    from openai import OpenAI
    return OpenAI(
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.environ.get("LLM_BASE_URL",
                                "https://generativelanguage.googleapis.com/v1beta/openai/"),
        max_retries=6,  # free tiers sometimes answer "busy" (429/503); wait and try again
    )


def call_llm(system, user):
    response = get_client().chat.completions.create(
        model=os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite"),
        temperature=0,  # same question -> same answer, as far as possible
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    return response.choices[0].message.content


def parse_json(text):
    """Models sometimes wrap JSON in ```json fences; take the outermost {...}."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON in model reply: {text[:200]}")
    return json.loads(text[start:end + 1])


def ask_llm(question, chunks, today, llm=call_llm):
    system = SYSTEM_PROMPT.format(today=today.isoformat())
    user = f"SOURCES:\n{format_sources(chunks)}\n\nQUESTION: {question}"
    raw = llm(system, user)
    try:
        return parse_json(raw)
    except (ValueError, json.JSONDecodeError):
        # one retry with a reminder; models occasionally add stray text
        return parse_json(llm(system, user + "\n\nReturn valid JSON only."))


# ---------------------------------------------------------------- 5. verification

def normalise(text):
    text = text.lower()
    for fancy, plain in {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}.items():
        text = text.replace(fancy, plain)
    return re.sub(r"\s+", " ", text).strip(" .")


def verify(result, docs):
    """Check every quote against the real document (and the row-chunks made from it).
    The model can claim anything; this check is done by plain code, not by the model."""
    by_id = {d.doc_id: d for d in docs}
    for claim in result.get("claims", []):
        doc = by_id.get(claim.get("doc_id"))
        if doc is None:
            claim["verified"] = False
            continue
        haystacks = [doc.body] + [c.text for c in make_chunks(doc)]
        quote = normalise(claim.get("quote", ""))
        claim["verified"] = bool(quote) and any(quote in normalise(h) for h in haystacks)
    claims = result.get("claims", [])
    result["verified_count"] = sum(c["verified"] for c in claims)
    if result.get("status") in ("answered", "partial") and claims and result["verified_count"] == 0:
        # nothing in the answer could be traced back to a document -> do not show it as fact
        result["status"] = "unverified"
        result["hidden_answer"] = result.get("answer", "")
        result["answer"] = ("The model gave an answer, but none of its quotes could be found "
                            "in our documents, so it is not shown. Please check the files directly.")
    return result


# ---------------------------------------------------------------- 6. freshness

def months_between(as_of, today):
    try:
        then = datetime.strptime(as_of, "%Y-%m").date()
    except ValueError:
        return None
    return (today.year - then.year) * 12 + (today.month - then.month)


def freshness_notes(result, docs, today):
    """If a verified claim with a number or ₹ amount comes from an old document, warn."""
    by_id = {d.doc_id: d for d in docs}
    notes = set()
    for claim in result.get("claims", []):
        doc = by_id.get(claim.get("doc_id"))
        if not doc or not claim.get("verified"):
            continue
        age = months_between(doc.as_of, today)
        if age is not None and age > STALE_AFTER_MONTHS and re.search(r"[0-9₹]", claim["quote"]):
            notes.add(f"{doc.doc_id} is from {doc.as_of} ({age} months ago): "
                      f"confirm this figure before using it with a client.")
    result["freshness"] = sorted(notes)
    return result


# ---------------------------------------------------------------- 7. knowledge gaps

def log_gap(question, result, path=None):
    """Every question we could not fully answer is a hint about missing knowledge."""
    path = Path(path or RESULTS_DIR / "knowledge_gaps.csv")
    path.parent.mkdir(exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["asked_at", "status", "question", "missing"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), result["status"],
                         question, result.get("missing", "")])


# ---------------------------------------------------------------- the whole pipeline

@dataclass
class Assistant:
    docs: list = field(default_factory=load_documents)
    today: date = field(default_factory=lambda: date.fromisoformat(
        os.environ.get("TODAY", date.today().isoformat())))

    def __post_init__(self):
        self.retriever = Retriever(self.docs)

    def ask(self, question, llm=call_llm, k=6):
        chunks = self.retriever.search(question, k=k)
        if not chunks:  # nothing even remotely related: don't spend an LLM call
            result = {"status": "not_found", "answer": "I could not find anything about this "
                      "in our documents.", "claims": [], "conflicts": [],
                      "missing": "No document matched the question."}
        else:
            result = ask_llm(question, chunks, self.today, llm=llm)
        result = verify(result, self.docs)
        result = freshness_notes(result, self.docs, self.today)
        result["retrieved"] = [c.doc.doc_id for c in chunks]
        if result["status"] != "answered":
            log_gap(question, result)
        return result


def render(question, result, docs):
    """Turn the JSON result into the text a colleague reads."""
    by_id = {d.doc_id: d for d in docs}
    claims = result.get("claims", [])
    out = [f"Q: {question}",
           f"Status: {result['status'].upper()} "
           f"({result.get('verified_count', 0)}/{len(claims)} quotes verified)",
           "", result.get("answer", "")]
    if claims:
        out += ["", "Evidence:"]
        for c in claims:
            mark = "verified" if c.get("verified") else "NOT FOUND IN SOURCE - ignore"
            out.append(f'  [{c.get("doc_id")}] "{c.get("quote")}"  ({mark})')
    for conflict in result.get("conflicts", []):
        out += ["", f"Conflict - {conflict.get('topic')}: {conflict.get('details')} "
                    f"(newer: {conflict.get('newer_source')})"]
    if result.get("missing"):
        out += ["", f"Not in our documents: {result['missing']}"]
    for note in result.get("freshness", []):
        out += [f"Check freshness: {note}"]
    cited = sorted({c["doc_id"] for c in claims if c.get("verified")})
    if cited:
        out += ["", "Sources:"] + [f"  {i}: {by_id[i].title}  ({by_id[i].path})" for i in cited]
    return "\n".join(out)
