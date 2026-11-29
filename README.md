# living-docs-rag-api

A retrieval-augmented question answering API over the [FastAPI documentation](https://fastapi.tiangolo.com/), built piece by piece without an orchestration framework so every step is visible: how documents are chunked, how the index stays in sync with a source that keeps changing, how search results are ranked, and what the model actually receives.

Ask in Spanish or English and get a streamed answer that cites the exact documentation section it came from.

> Work in progress. Ingestion, search, generation and evaluation work end to end; the web frontend and deployment are next.

## How it works

```
offline   docs (.md + code examples) → loader → chunkers → embeddings → Postgres + pgvector
online    question → vector search (hybrid and rerank optional) → prompt → Gemini → SSE stream
evals     golden set → retrieval metrics → answers → abstention, LLM judge
```

- **Incremental ingestion.** Each page is hashed after its code examples are inlined. Unchanged pages are skipped, chunks whose text did not change keep their vectors, and pages removed upstream are tombstoned instead of deleted.
- **Two chunking strategies side by side.** A recursive splitter (baseline) and a markdown-aware one that cuts on headings, never splits code blocks and keeps the section anchor for citations. Both are stored so they can be compared.
- **Local embeddings.** `google/embeddinggemma-300m` through fastembed (ONNX, CPU). It is multilingual, so Spanish questions find English docs.
- **Search.** Cosine search on a partial HNSW index per embedding model, Postgres full-text search, reciprocal rank fusion of both, and an optional cross-encoder reranker (`bge-reranker-v2-m3`).
- **Generation.** Gemini answers only from the retrieved sources and cites them as `[n]`. When the sources are not enough it replies with a fixed "not found" sentence instead of guessing. Sources are treated as data, not instructions. Rate limits, 5xx errors and timeouts are retried with backoff; an exhausted daily quota is not.
- **Streaming API.** `POST /ask` returns server-sent events: `sources`, then `delta` chunks, then `done` with latency and token counts.

## Evaluation

Every default in the API comes from a measurement, not a guess. The evaluation runs at two levels: whether search finds the right passages, and whether the model answers faithfully from them.

### Golden set

60 questions in [`evals/golden/golden.jsonl`](evals/golden/golden.jsonl), in Spanish and English: 40 answered by one section of the docs, 10 that need two sections and 10 that the docs do not answer at all (Stripe webhooks, Kafka, Datadog...). Each answerable question has its evidence, a verbatim quote from a docs page, and a reference answer. A retrieved chunk counts as relevant if it comes from that page and contains the quote, so the same set scores both chunkers. Questions were drafted with Gemini and reviewed by hand.

### Retrieval

`poe evals` runs the 50 answerable questions against 12 configurations, keeping the top 5 chunks the model would see. Results: [`evals/results/20261122-131606.json`](evals/results/20261122-131606.json).

| Configuration | recall@5 | MRR | nDCG@5 | p50 latency |
|---|---|---|---|---|
| **markdown · vector** (default) | **0.89** | 0.79 | 0.80 | 9 ms |
| markdown · vector · rerank | 0.88 | 0.75 | 0.77 | 17 s |
| markdown · hybrid | 0.76 | 0.60 | 0.63 | 28 ms |
| markdown · hybrid · rerank | 0.86 | 0.75 | 0.77 | 17 s |
| markdown · lexical | 0.34 | 0.27 | 0.28 | 22 ms |
| markdown · lexical · rerank | 0.66 | 0.60 | 0.61 | 18 s |
| recursive · vector | 0.86 | 0.81 | 0.81 | 14 ms |
| recursive · vector · rerank | 0.90 | 0.73 | 0.76 | 21 s |
| recursive · hybrid | 0.78 | 0.60 | 0.64 | 65 ms |
| recursive · hybrid · rerank | 0.88 | 0.71 | 0.74 | 22 s |
| recursive · lexical | 0.39 | 0.29 | 0.30 | 49 ms |
| recursive · lexical · rerank | 0.69 | 0.60 | 0.62 | 22 s |

Latency is search only; embedding the question adds about 190 ms. The reranker runs on CPU.

- **Vector search wins.** Full-text search is weak, and almost useless for Spanish questions (recall@5 of 0.13 to 0.17) because the corpus is in English. Fusing it with RRF pulls vector search down instead of helping.
- **The reranker is not worth it here.** It reaches the highest recall (0.90), one question more than the default, but costs about 20 s per question on CPU and lowers MRR.
- **The two chunkers are close.** Markdown chunks are shorter and keep the section anchor for citations, so they are the default.
- **A similarity threshold does not work.** The top score of unanswerable questions (0.45 to 0.65) overlaps with answerable ones (from 0.44, median 0.65): search measures whether a chunk is on topic, not whether it holds the answer. The best cut was right 50 times out of 60, exactly as often as always answering. Deciding "I don't know" is left to the model, which reads the content.

### Generation

`poe answers` runs the 60 questions through the full system (markdown · vector · k=5, `gemini-3.6-flash`) and `poe judge` grades the answers. Results: [`answers-20261127-093056.json`](evals/results/answers-20261127-093056.json), [`judge-20261127-094722.json`](evals/results/judge-20261127-094722.json).

| Metric | Question it answers | Measured by | Result |
|---|---|---|---|
| Correct abstention | Says "not found" when the docs have no answer | Code | **10 / 10** |
| False abstention | Says "not found" although the evidence was in its context | Code | **0 / 44** |
| Faithfulness | Every claim is supported by the retrieved sources | LLM judge | **50 / 50** |
| Correctness | Covers the key points of the reference answer | LLM judge | **49 / 50** |
| Citations | Cites, and only sources that exist | Code | **50 / 50** |

False abstention only counts questions whose evidence was retrieved: when search misses it, "not found" is the right answer and the error belongs to the retriever. Faithfulness and correctness are graded separately because they fail separately. The one answer marked incorrect (q023) is faithful to its sources, but search missed the passage with the key point, and the model answered with what it had instead of abstaining.

**The judge** is a different model (`gemini-3.5-flash-lite`) with temperature 0. It sees the same sources the answering model saw, the reference answer and the answer, and lists every unsupported claim. A judge that approves everything would also score 50/50, so it was validated twice:

- **Planted errors** (`poe judge-calibrate`): 12 real answers edited by hand with contradictions, invented options, facts that are true but absent from the sources, and omissions. It caught all 12 and pointed at the edited sentence each time. Cases: [`evals/golden/judge_calibration.jsonl`](evals/golden/judge_calibration.jsonl).
- **Human labels**: 10 answers graded by hand without seeing the judge's verdict. It agreed on faithfulness 10/10 and on correctness 9/10.

### Limitations

- The set is small: with 10 unanswerable questions, one mistake moves the rate by 10 points.
- The unanswerable questions are clearly off topic. The harder case, a question close to something the docs cover, is not represented yet.
- The golden set, the answering model and the judge are all Gemini, so they may share blind spots.
- All of this runs offline. Nothing checks an answer inside `/ask` before it reaches the user.
- The "not found" sentence is always in Spanish, even for English questions.

Answers and verdicts are cached in `.cache/evals/`, keyed by model and full prompt, so a run cut short by the free tier's daily quota resumes where it stopped.

## Stack

Python 3.12 · uv · FastAPI · PostgreSQL 16 + pgvector · psycopg 3 · fastembed · Google Gen AI SDK · pytest · ruff · GitHub Actions

## Running it locally

Requirements: Docker, [uv](https://docs.astral.sh/uv/) and a [Gemini API key](https://aistudio.google.com/).

```bash
cp .env.example .env            # then set GEMINI_API_KEY
uv sync
uv run poe up                   # Postgres + pgvector on localhost:5433
uv run poe migrate

# the corpus: FastAPI docs and their code examples only
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git data/fastapi
git -C data/fastapi sparse-checkout set docs/en/docs docs_src

uv run poe ingest               # first run downloads the embedding model (~1.2 GB)
uv run poe search "how do I make a query parameter optional?"
uv run poe api                  # http://127.0.0.1:8000/docs
```

Ask from the terminal:

```bash
curl -N -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I add custom headers to an HTTPException?"}'
```

## Tasks

| Command | What it does |
|---|---|
| `uv run poe up` / `down` | Start / stop Postgres |
| `uv run poe migrate` | Apply pending SQL migrations |
| `uv run poe ingest` | Incremental ingestion (`--limit N`, `--force`) |
| `uv run poe search "..."` | Compare vector, full-text and hybrid search (`--rerank`, `--strategy recursive`) |
| `uv run poe api` | Development server |
| `uv run poe golden` | Draft golden set candidates with Gemini, for review by hand |
| `uv run poe evals` | Retrieval metrics for the 12 search configurations |
| `uv run poe answers` | Full-system answers and abstention rates (needs `GEMINI_API_KEY`) |
| `uv run poe judge` | LLM judge: faithfulness and correctness of the latest `poe answers` run |
| `uv run poe judge-calibrate` | Checks the judge against answers with planted errors |
| `uv run poe check` | Lint, format check and tests, same as CI |

## Tests

`uv run poe check` runs ruff and the test suite. Tests run against a separate `ldr_test` database inside a transaction that is always rolled back, and use small fakes for the embedding model and the LLM, so they need no network access and no model downloads.

## Project layout

```
src/ldr/
  ingest/     loader, markdown parsing, chunkers, incremental pipeline
  embed/      embedding model interface + fastembed implementation
  retrieve/   vector, full-text, hybrid (RRF), reranking
  generate/   prompt, Gemini client, streamed answer events
  evals/      metrics, golden set, retrieval runner, answers, LLM judge
  api/        FastAPI app (/health, /ask)
db/migrations/  plain SQL migrations
evals/
  golden/     golden set and judge calibration cases
  results/    one JSON per run
tests/
```

## Roadmap

- [x] Incremental ingestion with two chunking strategies
- [x] Vector, full-text and hybrid search with reranking
- [x] Streamed answers with citations
- [x] Evaluation: golden question set, recall@k / MRR / nDCG, abstention, LLM-as-judge
- [ ] Next.js frontend
- [ ] Deployment (Render + Neon) and scheduled re-ingestion
- [ ] Prompt-injection tests and evals in CI
