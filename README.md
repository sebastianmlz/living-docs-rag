# living-docs-rag

A retrieval-augmented question answering API over the [FastAPI documentation](https://fastapi.tiangolo.com/), built piece by piece without an orchestration framework so every step is visible: how documents are chunked, how the index stays in sync with a source that keeps changing, how search results are ranked, and what the model actually receives.

Ask in Spanish or English and get a streamed answer that cites the exact documentation section it came from.

> **Try it:** [living-docs-rag-web.vercel.app](https://living-docs-rag-web.vercel.app), the web app ([source](https://github.com/sebastianmlz/living-docs-rag-web)). The API itself is at [living-docs-rag-api.vercel.app/docs](https://living-docs-rag-api.vercel.app/docs). It runs on free tiers (Vercel Container Runtime + Neon) with scale-to-zero, and each visitor gets 5 questions a day.

![The web app answering a question about Depends, with numbered citations and the documentation sections they come from](https://raw.githubusercontent.com/sebastianmlz/living-docs-rag-web/main/docs/images/answer.png)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture-light.svg" width="100%" alt="Two flows that share one Postgres database. Ingestion: each FastAPI docs page is hashed and skipped if it did not change; the rest are split into chunks by headings, and Gemini embeds only the chunks whose text changed. Question: POST /ask checks the visitor's daily limit and returns 429 if it was reached; otherwise Gemini embeds the question, vector search finds the 5 closest chunks, and Gemini writes an answer from them. The response streams the sources first, then the text with its citations.">
</picture>

The diagram shows the default path in production. Locally, embeddings can run on the CPU without calling Gemini, and hybrid search and reranking are optional.

- **Incremental ingestion.** Each page is hashed after its code examples are inlined. Unchanged pages are skipped, chunks whose text did not change keep their vectors, and pages removed upstream are tombstoned instead of deleted.
- **Two chunking strategies side by side.** A recursive splitter (baseline) and a markdown-aware one that cuts on headings, splits a code block only when it does not fit in one chunk, and keeps the section anchor for citations. Both are stored so they can be compared.
- **Embeddings, local or by API.** `google/embeddinggemma-300m` through fastembed (ONNX, CPU), or `gemini-embedding-2` at 768 dimensions, chosen with `EMBEDDING_MODEL`. Both are multilingual, so Spanish questions find English docs. Each chunk keeps a vector per model, so the two can be compared on the same index. Production uses the API one: the local model takes ~590 MB of RAM.
- **Search.** Cosine search on a partial HNSW index per embedding model, Postgres full-text search, reciprocal rank fusion of both, and an optional cross-encoder reranker (`bge-reranker-v2-m3`).
- **Generation.** Gemini answers only from the retrieved sources and cites them as `[n]`. When the sources are not enough it replies with a fixed "not found" sentence instead of guessing. Sources are treated as data, not instructions. Rate limits, 5xx errors, timeouts and transient network errors are retried with backoff; an exhausted daily quota is not.
- **Streaming API.** `POST /ask` returns server-sent events: `sources`, then `delta` chunks, then `done` with latency, token counts and `not_found`, which says if the docs did not have the answer. Errors carry a stable `code` (`rate_limited`, `quota_exhausted`, `unavailable`...) so the frontend can tell "try again in a moment" from "come back tomorrow".
- **Abuse protection for a public demo.** The free tier gives about 20 answers a day for the whole API, so one visitor could use them all up. Each visitor gets a daily limit, counted in Postgres so it survives the server sleeping. A question we fail to answer is given back. Visitors are identified by a salted hash of their IP: the header is configurable because `X-Forwarded-For` can be spoofed, and IPv6 counts per /64 network. Request bodies over 16 KB are rejected before parsing. `/health` never touches the database, so platform health checks don't keep the serverless database awake.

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

**Local vs API embeddings**, on the default configuration (markdown · vector). Results: [`evals/results/20261127-161951.json`](evals/results/20261127-161951.json).

| Embedding model | recall@5 | MRR | nDCG@5 | Embedding the question |
|---|---|---|---|---|
| `embeddinggemma-300m` (local, CPU) | 0.89 | 0.79 | 0.80 | ~190 ms |
| **`gemini-embedding-2:768`** (API) | **0.92** | **0.85** | **0.86** | ~470 ms |

The API model finds the right passage more often and ranks it higher, in both languages, and brings the server's memory from ~590 MB down to ~91 MB. The cost is a network call per question and the free tier's quota.

### Generation

`poe answers` runs the 60 questions through the full system (markdown · vector · k=5, `gemini-3.6-flash`) and `poe judge` grades the answers. It was run once per embedding model, since each one hands the model different sources. Results: local ([`answers`](evals/results/answers-20261127-093056.json), [`judge`](evals/results/judge-20261127-094722.json)) and Gemini ([`answers`](evals/results/answers-20261130-171703.json), [`judge`](evals/results/judge-20261130-172429.json)).

| Metric | Question it answers | Measured by | Local embeddings | Gemini embeddings |
|---|---|---|---|---|
| Correct abstention | Says "not found" when the docs have no answer | Code | **10 / 10** | **10 / 10** |
| False abstention | Says "not found" although the evidence was in its context | Code | **0 / 44** | **0 / 46** |
| Faithfulness | Every claim is supported by the retrieved sources | LLM judge | **50 / 50** | **50 / 50** |
| Correctness | Covers the key points of the reference answer | LLM judge | **49 / 50** | **49 / 50** |
| Citations | Cites, and only sources that exist | Code | **50 / 50** | **50 / 50** |

False abstention only counts questions whose evidence was retrieved: when search misses it, "not found" is the right answer and the error belongs to the retriever. That is why its denominator grows with Gemini embeddings, which retrieve the full evidence for two more questions. Faithfulness and correctness are graded separately because they fail separately. The one answer not fully correct is the same in both runs (q023: incorrect with local embeddings, partial with Gemini's). It is faithful to its sources, but search missed the passage with the key point, and the model answered with what it had instead of abstaining.

**The judge** is a different model (`gemini-3.5-flash-lite`) with temperature 0. It sees the same sources the answering model saw, the reference answer and the answer, and lists every unsupported claim. A judge that approves everything would also score 50/50, so it was validated twice:

- **Planted errors** (`poe judge-calibrate`): 12 real answers edited by hand with contradictions, invented options, facts that are true but absent from the sources, and omissions. It caught all 12 and pointed at the edited sentence each time. Cases: [`evals/golden/judge_calibration.jsonl`](evals/golden/judge_calibration.jsonl).
- **Human labels**: 10 answers graded by hand without seeing the judge's verdict. It agreed on faithfulness 10/10 and on correctness 9/10.

### Limitations

- The set is small: with 10 unanswerable questions, one mistake moves the rate by 10 points.
- The unanswerable questions are clearly off topic. The harder case, a question close to something the docs cover, is not represented yet.
- The golden set, the answering model and the judge are all Gemini, so they may share blind spots.
- The judge is a smaller model than the one it grades; the usual advice is a judge at least as strong. On the free tier the stronger models allow 20 requests a day, fewer than the 50 answers to grade, so what backs this judge is the validation above.
- All of this runs offline. Nothing checks an answer inside `/ask` before it reaches the user.
- The "not found" sentence is always in Spanish, even for English questions.

Answers and verdicts are cached in `.cache/evals/`, keyed by model and full prompt, so a run cut short by the free tier's daily quota resumes where it stopped.

## Stack

Python 3.12 · uv · FastAPI · PostgreSQL + pgvector · psycopg 3 · fastembed · Google Gen AI SDK · pytest · ruff · Docker · GitHub Actions · Vercel · Neon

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

## Deployment

The API runs on Vercel's Hobby plan using the Container Runtime (`"framework": "container"` in [`vercel.json`](vercel.json)) built from the [`Dockerfile`](Dockerfile), with the database on Neon. Both are in AWS `us-east-2` (`cle1` in Vercel, Ohio in Neon).

- **Image.** Two stages: dependencies are installed with uv in the first, and only the result is copied to a slim runtime that runs as a non-root user. The local embedding model (fastembed + onnxruntime, about 0.5 GB) is a separate dependency group that production does not install, so the API stays small and boots fast. `.dockerignore` is an allowlist, so secrets in `.env` can never end up in the image.
- **Configuration** comes from environment variables (`CLIENT_IP_HEADER=x-vercel-forwarded-for`, `CLIENT_HASH_SALT`, `DATABASE_URL`, `GEMINI_API_KEY`, CORS origins). Secrets are set in Vercel, never in the repo. `/health` reports `VERCEL_GIT_COMMIT_SHA` automatically.

**Pipeline.** Every PR to `main`, push to `main`, and weekly schedule runs [`ci.yml`](.github/workflows/ci.yml), except for documentation-only changes: lint, type check, tests against an ephemeral Postgres, `pip-audit` on production dependencies, Docker build with layer cache, smoke test, and Trivy scan (fails on fixable high or critical CVEs), publishing the verified image to GHCR on `main`. Vercel deploys `main` automatically when something inside the image changed, with instant rollback from the dashboard. It does not build pull requests, because each build stores an image and the Hobby plan keeps up to 50. Third-party actions, Python dependencies and base images are pinned and kept current by Dependabot.

## Keeping the docs up to date

[`ingest.yml`](.github/workflows/ingest.yml) updates the index in production every Monday with the current FastAPI docs. It can also be started by hand, against a test database or production.

1. It downloads the pages and their code examples, and shows what would change without writing anything.
2. It stops before writing if more than 10% of the indexed pages are missing, more than 5 code examples are missing, or more than 600 texts need new embeddings. The free tier of Gemini allows 1,000 per day, and `/ask` uses the same quota.
3. It calculates the new embeddings and replaces each page in one transaction, so the previous version stays searchable until the new one is ready.
4. It runs the golden questions with the configuration used in production. The summary of the run shows the changes and the metrics.

The first update, tested before on a copy of the database, changed 26 pages and used 101 embeddings. Recall@5 after it is 0.92 ([results](evals/results/20261223-021214.json)).

GitHub pauses scheduled workflows in public repositories after 60 days without activity. If that happens, it has to be enabled again from the Actions tab.

## Tasks

| Command | What it does |
|---|---|
| `uv run poe up` / `down` | Start / stop Postgres |
| `uv run poe up-all` | Postgres plus the API built from the production image, on port 8080 (needs `GEMINI_API_KEY`) |
| `uv run poe migrate` | Apply pending SQL migrations |
| `uv run poe ingest` | Incremental ingestion (`--dry-run`, `--max-embeds N`, `--limit N`, `--force`) |
| `uv run poe search "..."` | Compare vector, full-text and hybrid search (`--rerank`, `--strategy recursive`) |
| `uv run poe api` | Development server |
| `uv run poe golden` | Draft golden set candidates with Gemini, for review by hand |
| `uv run poe evals` | Retrieval metrics for the 12 search configurations |
| `uv run poe answers` | Full-system answers and abstention rates (needs `GEMINI_API_KEY`) |
| `uv run poe judge` | LLM judge: faithfulness and correctness of the latest `poe answers` run |
| `uv run poe judge-calibrate` | Checks the judge against answers with planted errors |
| `uv run poe check` | Lint, format check, types and tests, same as CI |

## Tests

`uv run poe check` runs ruff, mypy and the test suite. Tests run against a separate `ldr_test` database inside a transaction that is always rolled back, and use small fakes for the embedding model and the LLM, so they need no network access and no model downloads.

## Project layout

```
src/ldr/
  ingest/     loader, markdown parsing, chunkers, incremental pipeline
  embed/      embedding model interface + fastembed and Gemini implementations
  retrieve/   vector, full-text, hybrid (RRF), reranking
  generate/   prompt, language detection, Gemini client, streamed answer events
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
- [x] Next.js frontend: [living-docs-rag-web](https://github.com/sebastianmlz/living-docs-rag-web), live on Vercel
- [x] Deployment: Docker image built and scanned in CI, deployed on Vercel Container Runtime with Neon for Postgres
- [x] Scheduled re-ingestion
- [ ] Prompt-injection tests and evals in CI

## License

[MIT](LICENSE). The evaluation files in `evals/` quote the [FastAPI documentation](https://github.com/fastapi/fastapi), also under MIT, copyright (c) 2018 Sebastián Ramírez. This project is independent and not affiliated with FastAPI.
