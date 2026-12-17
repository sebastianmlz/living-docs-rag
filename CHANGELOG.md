# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Answers in the wrong language.** The system prompt is in Spanish and asked the model to answer in the question's language, but short or informal English questions still got Spanish answers (seen in production on 2026-12-16). The code now detects Spanish or English from the question, without new dependencies, and adds an explicit instruction next to it; the "not found" sentence stays untranslated so the frontend still recognizes it. Questions made only of code names get no instruction, as before.
- **Long answers cut at 30 seconds.** The Gemini SDK sends its HTTP timeout as the server deadline too (`X-Server-Timeout`), so Gemini stopped any answer that took longer than 30 s with `504 DEADLINE_EXCEEDED`, even while text was still arriving. Seen in production on 2026-12-16. Gemini now gets 120 s for the whole answer, while each HTTP step still times out after 30 s.

### Changed

- **CORS.** The blueprint now allows the deployed frontend (https://living-docs-rag-web.vercel.app) and its Vercel preview URLs, alongside `localhost:3000`.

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

[Unreleased]: https://github.com/sebastianmlz/living-docs-rag-api/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/sebastianmlz/living-docs-rag-api/releases/tag/v1.0.0
