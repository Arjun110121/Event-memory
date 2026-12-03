# Event Memory: a small, honest knowledge assistant

Answers questions about past events from five sample documents. It doesn't use the model's general
knowledge, it names the document behind every answer, and it says "not in our documents" instead of guessing.

## Run it (4 steps)

1. `pip install -r requirements.txt` (Python 3.10+)
2. Get a free Gemini API key at https://aistudio.google.com/apikey, then `cp .env.example .env` and paste the key into `.env`
3. `python run_tests.py` runs the 6 brief questions plus 3 trap questions and saves everything to `results/answers.md`
4. `python ask.py "your question"` asks one question; `python pitch.py` runs the stretch task (pitch outline)

`python -m pytest -q` runs the offline tests. They need no API key.

## What happens to a question

```
question
  -> search: BM25 keyword search over small chunks (each table row is its own chunk)
  -> LLM call: only those chunks + today's date; must return JSON with an exact quote per fact
  -> quote check (plain Python): is every quote really in the cited document?
  -> freshness check (plain Python): does any number come from a document older than 12 months?
  -> answer + evidence + conflicts + sources; anything unanswered goes to results/knowledge_gaps.csv
```

## Design decisions (and why)

| Decision | Why |
| --- | --- |
| The model must quote, and code checks the quote | A source label alone can be made up. A quote is either in the file or not, and Python checks that, not the model. If no quote is found, the answer is hidden. |
| Every document has a date (`as_of`), and today's date is in the prompt | Question 5 has two different rates for the same vendor. Without dates, the system cannot tell which one is current. |
| Freshness warning in code | Even the newest rate here is from 2025. A wrong rate in a pitch costs money, so any number older than 12 months gets a "confirm before using" note. |
| Knowledge-gap log | Questions it can't answer show the company what knowledge is missing (e.g. no Hyderabad vendors at all). |
| Table rows as separate chunks with their column names | A row like `SoundWave Pro, Jaipur, Sound, 60,000` means nothing without its headers. |
| Header tags on each file (city, event type, industry) | These are the Part B tags. They also help search: "pharma" finds a document that says "pharmaceutical". |
| BM25 keyword search instead of embeddings | For 5 files it is enough, free, and needs no second API. For 6,000 files I would add embeddings (hybrid search). |
| `openai` client pointed at Gemini | One code path for any provider: Gemini's free tier for the demo, any other provider by changing `.env`. |
| Model `gemini-3.5-flash-lite`, with 6 automatic retries | `gemini-2.5-flash` returned 404 (closed to new projects) and `gemini-3.8-flash` returned 503 (busy) on the free tier. The lite model answered all 9 questions. Retries handle short busy spells. |

## Files

- `memory.py`: the whole pipeline (load, chunk, search, ask, verify, freshness, gap log)
- `ask.py`: command-line questions · `run_tests.py`: the test questions · `pitch.py`: stretch task
- `data/`: the five sample documents, with tags at the top of each file
- `tests/test_offline.py`: checks search, quote checking, freshness and gap logging with a fake LLM

## Known limits

- Keyword search misses synonyms that share no letters (e.g. "audio" vs "sound").
- The quote check proves a quote exists, not that the model read it correctly. A human still reviews anything going to a client.
- No access control yet: everyone sees everything. Fine for five sample files, not for real data.

## Results

The files in `results/` come from a real run on 3 December 2026. After running, `results/answers.md` holds every answer (readable text + raw JSON) and
`results/pitch_outline.md` holds the stretch output, and `results/knowledge_gaps.csv` lists the questions it could not answer. The analysis (weak answers, the catch in
question 5, scaling to 6,000 files) is in the submission document, Part D.

`research/extraction_test.py` is the Part C mini-benchmark (Docling vs PyMuPDF4LLM on a PDF,
a deck, an Excel sheet and a scanned invoice).
