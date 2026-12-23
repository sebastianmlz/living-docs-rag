# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.0] - 2026-12-22

### Added

- **Dry run for ingestion.** `poe ingest --dry-run` shows the new, changed and removed pages and how many texts would be embedded, without writing to the database or calling the model.
- **Embedding limit for ingestion.** With `--max-embeds N`, a run that needs to embed more than N texts stops before writing anything. `/ask` uses the same daily quota, so a large change in the docs could leave it without search.
- **Weekly update of the docs.** `ingest.yml` runs every Monday, or by hand, and downloads the current FastAPI docs, shows the dry run, runs the ingestion and writes a summary with the changes. It also measures the search with the golden questions.

### Changed

- **Ingestion no longer needs fastembed to count tokens.** It uses `tokenizers`, in its own `ingest` dependency group, so an ingestion with the Gemini API does not install about 0.5 GB. The tokenizer is pinned to a revision, and the chunks are the same as before.

### Fixed

- **An incomplete copy of the docs could empty the index.** Pages missing from the FastAPI repository are removed from the index, so an empty or partial folder removed them all. Ingestion now stops before writing anything when more than 10% of the indexed pages are missing, unless it runs with `--allow-mass-delete`.
- **Pages could lose their code examples.** The examples are in `docs_src`, outside the docs folder. Without it, 92 of the 157 pages were saved with a comment in place of the code. Ingestion now stops before writing anything when more than 5 examples are missing.
- **Changed pages left the search while they were updated.** Their old chunks were deleted first and the new vectors came at the end of the run, or on the next day if the quota ran out. The vectors are now calculated first and each page is replaced in one transaction, so the previous version stays searchable until the new one is ready.
- **Two notices were treated as pages.** `agent-banner.md` and `translation-banner.md` are inserted in other FastAPI pages and cannot be cited. Ingestion now skips them.
- **Deployments failed when the image registry was full.** Vercel stored an image for every push to any branch, up to the 50 of the Hobby plan. It now builds only `main`, and only when something inside the image changed.

## [1.2.0] - 2026-12-22

### Added

- **`not_found` in the `done` event.** `true` when the docs did not have the answer, so clients no longer need to compare the "not found" sentence. The evals and `/ask` share the same rule.
- **`/ask` fully described in OpenAPI.** `/docs` said it returned an empty JSON. It now documents each streamed event, with an example that a test compares with a real answer, and the 400, 411, 413, 429 and 503 errors with their codes.
- **MIT license.**

### Changed

- **Types checked with mypy** in CI and in `poe check`.
- **Dependencies updated,** including FastAPI 0.168, psycopg 3.3.10, sse-starlette 4 and google-genai 3.12. fastembed stays at 0.9.1 and is updated only by hand, because the published evals depend on its vectors.

### Fixed

- **Database connection held during the whole answer.** FastAPI closes `yield` dependencies after the response is sent, so `/ask` kept its Postgres connection open while the model was writing. It is now released as soon as the search is done.
- **Empty or cut answers reported as complete.** `/ask` ignored why Gemini stopped writing, so an answer that was empty, or cut by the token limit or a content filter, ended with a normal `done`. It now ends with an `unavailable` error and the reason goes to the log.
- **Long waits when Gemini does not respond.** Each attempt had its own 30 s limit, but nothing limited the total, and an error took over 80 s to appear in production on 2026-12-22. `/ask` now waits at most 45 s (`ASK_FIRST_TEXT_TIMEOUT_S`) for the first text, search and retries included. An answer that has already started is not cut, and ingestion and evals keep their own limits.
- **Failed questions counted against the visitor.** A question is counted before searching, so failures on our side used up the daily limit. It is now given back when the search fails or the model writes nothing. A partial answer still counts.
- **Missing IP salt went unnoticed.** Without `CLIENT_HASH_SALT`, the stored hash of an IPv4 address can be reversed by trying them all. The API now refuses to start without it when it runs behind a proxy (`CLIENT_IP_HEADER`) with a daily limit.

## [1.1.0] - 2026-12-20

Production stability polish, hardening, and migration from Render to Vercel Container Runtime.

### Added

- **Vercel Container Runtime deployment.** Added `vercel.json` (`framework: "container"`, region `cle1` / AWS `us-east-2` alongside Neon) and `VERCEL_GIT_COMMIT_SHA` fallback for `APP_VERSION` so `/health` reports the deployed commit SHA on Vercel. Removed `render.yaml` and `.github/workflows/deploy.yml` after cutting over production to `https://living-docs-rag-api.vercel.app`.

### Fixed

- **Answers in the wrong language.** The system prompt is in Spanish and asked the model to answer in the question's language, but short or informal English questions still got Spanish answers (seen in production on 2026-12-16). The code now detects Spanish or English from the question, without new dependencies, and adds an explicit instruction next to it; the "not found" sentence stays untranslated so the frontend still recognizes it. Questions made only of code names get no instruction, as before.
- **Long answers cut at 30 seconds.** The Gemini SDK sends its HTTP timeout as the server deadline too (`X-Server-Timeout`), so Gemini stopped any answer that took longer than 30 s with `504 DEADLINE_EXCEEDED`, even while text was still arriving. Seen in production on 2026-12-16. Gemini now gets 120 s for the whole answer, while each HTTP step still times out after 30 s.
- **Blank questions consuming quota.** `AskRequest` now strips leading and trailing whitespace before validating `min_length=3`, so whitespace-only questions return `422` instead of consuming a visitor's daily limit.
- **Database errors returning plain-text 500.** Postgres connections now set a 10 s `connect_timeout`, and `psycopg.OperationalError` is mapped to a structured `503 unavailable` JSON response with CORS headers.
- **Unhandled Gemini transport errors.** `GeminiClient` and `with_retries` now catch `httpx2.TransportError` (not just `TimeoutException`), retrying transient network and protocol errors when opening a stream and emitting a clean `error` SSE event if a connection drops mid-stream.
- **Embedding pacer thread safety.** `Pacer` in `GeminiEmbedder` now guards its sliding-window deque with a `threading.Lock` (released while sleeping) for concurrent `POST /ask` requests.
- **Embedding HTTP timeout and online retries.** `GeminiEmbedder` now sets a 30 s HTTP timeout on its client, and the API lifespan configures shorter retry defaults (3 attempts, 1 s base delay) while keeping batch-oriented defaults for ingestion.
- **Minor API and prompt hardening.** `<source` / `</source` escaping in prompts is now case-insensitive, `411` responses for missing `Content-Length` return `code: "length_required"`, and Gemini HTTP clients are closed cleanly on FastAPI lifespan shutdown.

### Changed

- **CORS.** The blueprint now allows the deployed frontend (https://living-docs-rag-web.vercel.app) and its Vercel preview URLs, alongside `localhost:3000`.
- **Google Gen AI SDK 3.** Upgraded `google-genai` to 3.x (using `httpx2` for timeouts), kept generation and embeddings pinned to `v1beta`, and added local HTTP server tests for retries and deadlines.

## [1.0.0] - 2026-11-30

First complete version of the backend, running in production.

### Added

- **Ingestion.** Incremental ingestion of the FastAPI docs with their code examples inlined. Unchanged pages are skipped, unchanged chunks keep their vectors, and pages removed upstream are tombstoned. Two chunking strategies are stored side by side: recursive and markdown-aware.
- **Embeddings.** Local `embeddinggemma-300m` for development and evals, or `gemini-embedding-2` (768 dimensions) by API in production. Each chunk keeps a vector per model.
- **Search.** Vector search on a partial HNSW index per model, Postgres full-text search, reciprocal rank fusion and an optional cross-encoder reranker.
- **Generation.** `POST /ask` streams server-sent events: `sources`, `delta` and `done` or `error`. Answers come only from the retrieved sources and cite them as `[n]`. Without enough evidence, the model replies with a fixed "not found" sentence instead of guessing.
- **Evaluation.** A golden set of 60 questions in Spanish and English, retrieval metrics (recall@k, MRR, nDCG) for 12 configurations, abstention rates, and an LLM judge for faithfulness and correctness. The judge was validated against planted errors and human labels. Every API default comes from these results.
- **Abuse protection.** A daily per-visitor limit on `POST /ask`, counted in Postgres. Visitors are identified by a salted IP hash, read from a configurable header, never from `X-Forwarded-For`. Exhausted Gemini quota gets its own error code, request bodies over 16 KB are rejected, CORS supports Vercel preview URLs, and `/health` stays away from the database.
- **Deployment.** A two-stage Docker image: non-root, without the local model, with Debian security updates applied. CI runs lint, tests, a dependency audit, an image smoke test and a Trivy scan, then publishes the image to GHCR. A deploy workflow ships it to Render by digest, waits for `/health` to report the new commit and checks the database. Rollback means redeploying an older SHA. Dependabot keeps actions, dependencies and base images current.

[Unreleased]: https://github.com/sebastianmlz/living-docs-rag/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/sebastianmlz/living-docs-rag/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/sebastianmlz/living-docs-rag/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/sebastianmlz/living-docs-rag/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/sebastianmlz/living-docs-rag/releases/tag/v1.0.0
