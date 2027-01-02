# Changelog

All notable changes to LatentGate will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `/v1/chat/completions` dropped the assistant's earlier messages and ignored `stream`,
  `temperature` and `max_tokens`. It now sends the whole conversation, streams, honours those
  options (`max_tokens` up to the server's limit) and accepts text content given as a list
- `/v1/chat/completions` no longer puts a LatentGate banner in front of every answer, and a
  failed provider is now a 502 instead of a 200 that returned your own prompt as the answer
- Streaming any response to a JSON request froze the API server
- Streaming from Google and AWS Bedrock returned nothing
- Ollama silently cut prompts longer than 2,048 tokens. The context now grows with the prompt
- A stream that broke halfway was followed by a second full answer from the fallback model
- The MCP `get_stats` tool always reported zero savings for the offline tools. It now counts
  them, and no longer needs Ollama
- `/stats` overstated the compression ratio after `/compress/batch`
- `/compress/batch` and `/v1/chat/completions` now have a total size limit
- VS Code: "Configure MCP Server" wrote to a setting that does not exist. It now opens VS
  Code's own MCP install prompt
- `scripts/quickstart.sh` stopped whatever program was using its port. It now asks for
  another port, and pulls models when Ollama runs outside Docker

### Added

- `LATENTGATE_REMOTE_TEMPERATURE` (`remote_temperature`, default 0.3)

### Changed

- The generic agent skill and the Cursor and Continue configs describe the current tools
- GitHub Actions updated to their Node 24 versions

### Removed

- `security.validate_remote_base_url` and `is_private_or_reserved_host`: nothing called them, so
  they gave no protection

## [2.0.0] - 2027-01-02

### Removed (breaking)

- `latent_gate.plugin_system`, `latent_gate.multilang` (and the `multilang` extra) and
  `latent_gate.logging_config`, with the names `latent_gate` exported from them. Nothing in
  LatentGate used them. Use Python's `logging.basicConfig` for logging setup
- `LATENTGATE_LOG_JSON` and `LATENTGATE_LOG_FILE` from the docs and Docker files: they had no effect
- `async_query`, `async_query_text`, `async_query_batch` (use `AsyncLatentGatePipeline`),
  `get_tracker` (use `CostTracker`), `get_metrics_app` (use `setup_metrics`) and
  `generate_default_config` (use `save_config(PipelineConfig(), path)`)
- The Helm chart, a duplicate Grafana dashboard, a duplicate copy of the agent skill, and the
  Vercel deploy workflow

### Fixed

- **`aggressive` dropped the point and kept the courtesy**: on an everyday email it deleted the
  date and the task and kept "don't hesitate to let me know"; a single sentence came back empty.
  From a 425-token prompt it deleted the persona, the topic and the follow-up steps. Whole
  sentences are now dropped only when you give a question or a token budget.
  `aggressive` now also drops articles and intensifiers
- **`estimate_cost()` crashed** with a missing `savings_pct`. It now takes the saving you measured
  and assumes none by default. Free local models no longer report "100% saved"
- **Image descriptions could be the prompt's own template** (`"obj1"`, `"1 sentence"`): the vision
  model is now asked for plain text. Results no longer carry `extraction_confidence`, which was a
  fixed number and not a measurement
- **Stretched words were kept letter by letter**: `HELLLLLOOOOO` now becomes `HELLO`, `sooooo`
  becomes `so`, and `!!!!!!` becomes `!`. Keys, hashes, hex and DNA sequences are left alone
- **Ordinary writing barely shrank**: more courtesy sentences, openers ("As you may already know,")
  and wordy phrases are removed. The test email goes from 149 to 66 tokens with every fact kept
- **Different errors were folded into one line**: log lines whose quoted text or URLs differed
  (`reason="disk full"` / `reason="OOM killed"`) counted as "similar", so the distinct values
  vanished. Lines are now compared by their real content
- **Rare values were blurred into a range**: one `status=500` among 200s became `200…500`. The
  first line showing each rare value is now kept, and fields with few values show counts
  (`status=200×58/500×1`)
- **`lossless` changed content**: it squeezed spaces inside single-quoted strings, tables and
  code, and removed blank lines and trailing spaces inside fenced code. Unlabelled fences are
  now treated as logs only when most lines look like logs
- **Filler removal edited code**: unfenced code and single-quoted strings are left alone, and
  `read_file_optimized` returns source/config files unchanged unless `aggressive` or
  `max_tokens` is used
- Filler removal no longer touches log lines (it closed up `error : failed`)
- `docker-compose.yml` was invalid: Prometheus and Grafana sat under `volumes:`
- `/query/conversation` and `/query/documents` now enforce the documented total size limit
- README and integration claims that were never measured (speed percentages, "2.85x fewer calls",
  "~80%") are gone
- Empty TSV cells, repeated code paragraphs and Unicode joiners (emoji, Persian, Indic) are kept

### Added

- `scripts/public_benchmark.py`: reproducible tests on Loghub, HotpotQA and MeetingBank-QA, with
  results in the README
- 50-second explainer video (website and README)
- One-click install links for Cursor and VS Code (README and website)

### Changed

- **Log folding works on real, mixed logs**: similar lines fold even when other messages sit between
  them (per 500-line window). Tokens saved on Loghub went from 11.8% to 77.2% (82.4% on the 8
  systems not used for tuning), with every labelled event type still visible. Individual IDs and the
  order of folded lines are not kept; use `lossless` for that
- Lines containing an ID named in `question` are never folded
- JSON log lines and more timestamp styles are recognised; dated CSV rows are treated as data
- README and tool descriptions quote measured results on public logs instead of ~90%
- PyPI description and keywords now describe the MCP server and optimizer
- Website rebuilt around a real in-browser demo: the published latent-gate package runs via
  Pyodide on the visitor's machine (nothing uploaded), with one-click samples and the three
  levels. Replaces a demo that called a non-existent API and showed mock output. Pricing now
  shows the free local install and the hosted plans. Published on GitHub Pages
- Links to the official LatentGate Context Saver skill on Agensi (README and website)
- Corrected the README demo numbers: the 400-line log is 13,641 -> 145 tokens with tiktoken
  (98.9% saved). The earlier 12,037 -> 127 figures came from the built-in estimator but were
  labelled as tiktoken

## [1.4.2] - 2026-10-08

### Changed

- LICENSE: new "No Hosting as a Service" clause. The Software may not be offered to third
  parties as a hosted, managed or API service (free or paid, including re-listing on a
  marketplace or gateway). Personal and internal business use remain permitted, and the
  hosted offering operated by the author is the only licensed one. This is a licence-only
  release; the code is identical to 1.4.1

## [1.4.1] - 2026-10-08

### Changed

- README leads with the offline optimizer: a measured 12,037 -> 127 token log example, the
  one-line Claude Code install, and a plain statement of what is exact (`lossless` level, code,
  URLs, quoted strings) versus traded at the default level (IDs inside folded log runs)
- `fetch_url_optimized` description no longer claims every number survives; it points to
  `level=lossless` for when every line must be kept

## [1.4.0] - 2026-10-08

### Added

- Hosted MCP mode: `latent-gate mcp --http` serves stateless streamable HTTP at `/mcp`
  plus `/health`, for paid gateways such as mcprush. Optional Bearer auth via
  `LATENTGATE_API_KEY`; disk-reading tools and `get_stats` are hidden, Ollama tools are
  opt-in via `LATENTGATE_HOSTED_OLLAMA`, and input is capped at 2MB per call
- `Dockerfile.mcp`: small image for the hosted MCP server with the tokenizer baked in
- `fetch_url_optimized` MCP tool (local and hosted): fetch a URL, reduce HTML to visible
  text, then run the optimizer. Refuses non-public addresses (checked on the connected
  socket, so DNS rebinding can't reach localhost or cloud metadata) and follows redirects
  with the same check on every hop

## [1.3.1] - 2026-09-25

### Added

- `latent-gate mcp` subcommand starts the MCP server. MCP registry clients launch PyPI
  servers as `uvx <package> [args]`, which runs the `latent-gate` CLI — previously that
  started the CLI (and waited on stdin) instead of the MCP server
- Published to the official MCP Registry as `io.github.KathanModh259/latent-gate`

### Changed

- Docker image builds in CI on every push; website build attached to releases as one zip

## [1.3.0] - 2026-09-24

**Upgrade recommended for all 1.2.4 users of `latent-gate-api`** — the REST server in 1.2.4 returned 404 for every route.

### Added

- **Deterministic token optimizer** (`latent_gate.optimizer`, `from latent_gate import optimize`) — protected spans (code, URLs, quotes) restored byte-for-byte; lossless whitespace/JSON/duplicate folding; log-run folding that keeps first/last lines and value ranges; pleasantry and filler-phrase removal ("Could you please, if at all possible, kindly…" → the instruction, while soft preferences like "if possible" are kept); BM25 question-aware sentence selection under a token budget that never drops the user's ask. Output never exceeds the input and is deterministic, so provider prompt caching keeps working. Levels: `lossless`, `balanced` (default), `aggressive`
- **Fact-checked LLM compression** — a local-LLM rewrite is used only if it is smaller *and* keeps every number, identifier, URL, file name and code span; otherwise the deterministic result is sent
- **Question-aware RAG compression** — `query_documents` spends the budget on the most relevant sentences across all documents and drops irrelevant documents entirely
- **Real token counting** — `tiktoken` (`o200k_base`) via the new `[tokens]` extra, with a calibrated fallback estimate (~6% mean error)
- **Reproducible benchmark** — `latent-gate --optimizer-benchmark` (no Ollama needed) reports tokens saved and facts kept per level
- CLI: `--level`, `--deterministic`, `--max-tokens`; config/env: `compression_level`, `compression_strategy`; `/compress` responses include `method`

### Fixed

- **Reported savings were not measured** — original and compressed sizes used different formulas (unchanged text reported 1.2x savings), and the no-Ollama fallback hard-coded a 4x claim; all counts now use the same real tokenizer
- **Compression silently dropped content** — the compact payload capped constraints at 5 and truncated code to 300 chars; the fallback kept only the first/last 20% of lines (or 35%/20% of words)
- **~80 tokens of fixed overhead per cloud call** — the system prompt (65 → 24 tokens) described every input as "visual scene data"; text queries also sent the question twice plus a filler "Process and respond." question
- Website demo displayed a hard-coded "80%" whenever the API reported 0 tokens saved
- **Cloud answers were truncated at 500 tokens** — every provider hard-coded `max_tokens: 500`; now `max_output_tokens` (default 4096, `LATENTGATE_MAX_OUTPUT_TOKENS`), and a cut-off answer logs a warning instead of looking complete. Anthropic refusals raise a clear error
- **API server served no routes** — the default `app` was created before its routers were populated; every endpoint (including `/health`) returned 404 in the CLI, Docker image and Helm chart
- **Wrong model sent to non-OpenAI providers** — `remote_model` defaulted to `gpt-4o-mini` for every provider (e.g. Anthropic, Google, Groq, Ollama); it now defaults per provider, including when set via `LATENTGATE_REMOTE_PROVIDER`
- **Dedup cache could return another query's answer** — keys used only a 500-char prefix, mixed compress-only and full queries, and cached transient "decode skipped" errors; keys now hash the full input, and image keys hash file contents
- **Selective decoding ignored the question** — asking a new question about a similar frame returned the previous answer
- **Missing Ollama model crashed instead of falling back** — HTTP errors (e.g. 404 for an unpulled model) now engage the model fallback chain with an `ollama pull` hint
- **Offline-first mode sent the cloud model name to Ollama** — now uses `offline_model`; the automatic Ollama fallback also honours it
- **OpenAI-compatible endpoint dropped the system prompt** — `system` messages are now forwarded to the decoder
- `import latent_gate` / `from latent_gate import *` failed without numpy on a base install
- Loading plugins from a directory always failed (`importlib.util` not imported)
- `LATENTGATE_TRACK_COSTS` and `LATENTGATE_COST_DB_PATH` were documented but ignored
- `/query/universal` returned 400 instead of 403 for disallowed image paths; path-validation 403s could surface as 500s
- Non-UTF-8 JSON bodies crashed the request middleware

### Security

- `/compress` and `/ws/compress` now require `LATENTGATE_API_KEY` when it is configured (WebSocket clients may pass `?api_key=`)
- `/compress` input capped at 100k characters; WebSocket input is length-checked and shares the API concurrency limit
- File paths are redacted from every query response, not just image/text queries

### Changed

- API server starts immediately and warms models in the background (`LATENTGATE_PRELOAD=false` to disable), so health probes pass during warm-up
- Model preload probes Ollama once and skips cleanly when it is down, instead of retrying every model (startup went from minutes to ~2s without Ollama)
- When the Ollama server is unreachable, compression falls back immediately instead of trying each model in the chain
- Anthropic default model is now `claude-sonnet-5`; pricing added for `claude-sonnet-5` and `claude-haiku-4-5`
- Package version is single-sourced from `latent_gate.__version__`
- New env vars: `LATENTGATE_MAX_CONCURRENT_REQUESTS`, `LATENTGATE_MAX_IMAGE_DIMENSION`

### CI / Release

- CI now runs on `master` (it previously targeted a non-existent `main` branch and never ran)
- Fixed VS Code extension job paths (`integrations/vscode-extension`)
- New packaging job builds the sdist/wheel, runs `twine check --strict`, and smoke-tests the wheel in a clean venv
- Publishing is gated on the full CI suite, verifies the release tag matches the package version, and dry-runs TestPyPI before PyPI

## [1.2.4] - 2026-07-13

### Added

- **Model routing layer** — `text_fast_model` (phi3:mini), `text_smart_model` (qwen2:7b), `embedding_model` (nomic-embed-text); `get_model_for_task()` and `get_fallback_chain()` for intelligent model selection
- **Complexity detection** — `_is_complex(text)` routes long/code-heavy prompts to smart model automatically
- **Fallback compression** — Algorithmic text compression when Ollama is unavailable (`_fallback_compress`)
- **VS Code extension Python bundling** — `latent_gate/` source included in VSIX for standalone worker operation
- **CI/CD** — Frontend build, VS Code extension packaging, Docker image publishing
- **Deployment configs** — `vercel.json` for website, Helm chart, Homebrew/Winget formulas

### Changed

- **Config** — `predictor_model` deprecated; backward-compat maps to `text_fast_model`
- **Docker** — `ollama-init` now pulls all 5 models (llava, phi3, qwen2, nomic-embed, llama3)
- **Security** — CSP headers tightened (removed `unsafe-eval`); XSS fixes in web UI
- **UI** — Loading spinner, progress bar, copy-to-clipboard button, input validation (50k char limit)
- **Packaging** — Cleaned up repo structure (removed docs/examples/marketing from main branch)

### Fixed

- `python -m build` compatibility with setuptools 83+ (license expression vs classifier conflict)
- VS Code extension worker path resolution (now uses extension directory, not parent)

## [1.2.3] - 2026-07-13

### Fixed

- VS Code extension Python worker crash — `latent_gate/` now bundled in VSIX
- Worker PYTHONPATH resolution for production installs

## [1.2.2] - 2026-07-13

### Changed

- Model routing layer integrated across all processors
- Environment variables, docker-compose, and Dockerfile updated for new models
- All builds (website, PyPI, VSIX) verified passing

## [1.2.1] - 2026-06-24

### Changed

- **VS Code extension redesign** — Dashboard now has inline text input with Ctrl+Enter to compress, live loading states, and proper status display
- **VS Code tools tab** — Cleaner layout with shortcut rows, tool descriptions with savings percentages
- **CLI speed** — `--compress-only` bypasses full pipeline, uses TextProcessor directly (~3x faster)
- **Text compression** — Removed input truncation limits, supports any prompt length
- **Ollama optimization** — Added `keep_alive` and `num_ctx` for faster inference

### Fixed

- VS Code webview broken `$(icon)` syntax (replaced with Unicode)
- Dashboard stats displaying wrong values (apiCalls instead of tokensSaved)
- CLI PowerShell angle bracket handling
- `compress_prompt` output truncation at 200 tokens

## [1.2.0] - 2026-06-24

### Fixed

- **Config save/load** — `_config_to_dict()` now includes `offline_first`, `offline_model`, `adaptive_compression`, `target_token_budget` (were silently dropped)
- **Adaptive compression** — `complexity`/`max_tokens` now actually passed to `TextProcessor.compress()` instead of being computed and discarded
- **Root logger hijack** — `pipeline.py` no longer calls `logging.basicConfig()`; uses library-scoped logger instead
- **Resource leaks** — Removed unused `ThreadPoolExecutor` from `LocalProcessor` and `AsyncLatentGatePipeline`
- **Dead code** — Removed unused `_model = None` from `selective_decoder.py`

### Changed

- **Refactored `remote_decoder.py`** — Extracted `OpenAICompatibleDecoder` base class; 9 decoder classes now share streaming/SSE logic (742 → 360 lines, -51%)
- **`TextProcessor` uses `FastClient`** — Now benefits from connection pooling and `keep_alive` instead of raw `requests.post()`
- **Consolidated examples** — Merged 5 redundant example files into single `providers.py`
- **Removed redundant files** — `requirements.txt`, `requirements-dev.txt`, `publish.py`, `MANIFEST.in`, duplicate MCP server
- **Updated `.gitignore`** — Added `.latentgate_costs.db`, `*.db` patterns

## [1.1.0] - 2026-06-23

### Added

- **LangChain Integration** — Use LatentGate as a LangChain LLM and Tool for chains, agents, and pipelines
- **LlamaIndex Integration** — Use LatentGate as a LlamaIndex QueryEngine and Retriever
- **Groq Provider** — Fast inference via Groq API (llama-3.1-8b-instant, mixtral-8x7b)
- **DeepSeek Provider** — DeepSeek Chat and Coder models
- **Together AI Provider** — Together AI inference (Llama-3, Mixtral)
- **Azure OpenAI Provider** — Azure OpenAI deployments
- **AWS Bedrock Provider** — AWS Bedrock models via boto3
- **Offline-First Mode** — Full pipeline without cloud API (local Ollama answering)
- **Adaptive Compression** — Dynamically adjust compression based on query complexity
- **Semantic Deduplication** — Skip similar queries in batch processing
- **Streaming Cost Estimation** — `estimate_cost()` method for real-time cost projections
- **GitHub Pages Site** — Landing page with features, providers, and community links
- **Codecov Integration** — Code coverage reporting in CI
- **Community Section** — Discord, GitHub Discussions, Twitter links in README
- **Helm Chart** — Kubernetes deployment with Ollama sidecar, autoscaling, and secrets management
- **Homebrew Formula** — macOS installation via Homebrew
- **Winget Manifest** — Windows installation via Windows Package Manager
- **Awesome Lists** — Submission guide for awesome-ollama, awesome-mcp, awesome-local-ai, awesome-python, awesome-langchain, awesome-llamaindex
- **Product Hunt Guide** — Launch preparation and strategy guide

### Changed

- Updated multi-provider support in README and features table
- Added new optional dependencies: `langchain`, `bedrock`
- Updated cost tracker with pricing for Groq, DeepSeek, Together, Azure, Bedrock
- Added provider documentation to integrations README

## [1.0.0] - 2026-06-22

### Fixed

- **`query_universal` parallel text compression** — Fixed missing `question` parameter in parallel text processing path
- **Parallel batch result ordering** — Fixed sorting bug where error results would cluster at index 0
- **`query_image_upload` missing null check** — Added pipeline null check to prevent `UnboundLocalError`
- **`api_server.py` missing fastapi import guard** — Graceful error message when fastapi not installed
- **`api_server.py` dead code removal** — Removed unused `PipelineConfig` instantiation
- **`cost_tracker.py` SQLite column indices** — Fixed all 15+ off-by-one indices that caused `TypeError` on `get_statistics()`
- **`logging_config.py` variable shadowing** — Fixed local `logger` shadowing module-level `logger`
- **`cost_tracker.py` and `config_loader.py` parameter shadowing** — Renamed `format` to `fmt` to avoid built-in shadowing
- **`Dockerfile` missing API dependencies** — Changed to install `[api]` extras so API server works in Docker
- **`docker-compose.dev.yml` broken build target** — Fixed to use full build with API dependencies
- **CI workflow missing optional dependencies** — Changed to install `[all]` extras for proper testing
- **`MANIFEST.in` missing `pyproject.toml`** — Added for correct wheel builds
- **README navigation links** — Fixed broken anchor links with extra `-` prefix
- **README VS Code extension ID** — Fixed publisher name mismatch
- **README Video Processing example** — Added missing `PipelineConfig` setup

### Changed

- Bumped all version references from 0.5.x to 1.0.0
- Updated README with PowerShell/CMD env var syntax
- Updated README with production-ready documentation

## [0.5.3] - 2026-06-22

### Fixed

- **`query_universal` parallel text compression** — Fixed missing `question` parameter in parallel text processing path, which prevented context-aware compression (condense mode)
- **Parallel batch result ordering** — Fixed sorting bug where error results would all cluster at index 0 instead of preserving original order
- **`query_image_upload` missing null check** — Added pipeline null check in the image upload endpoint to prevent `UnboundLocalError`
- **Dead code removal** — Removed unused `PipelineConfig` instantiation in `/query/image` endpoint
- **Variable shadowing in `logging_config`** — Fixed local `logger` variable shadowing module-level `logger`
- **Parameter shadowing in `cost_tracker` and `config_loader`** — Renamed `format` parameter to `fmt` to avoid shadowing built-in

## [0.5.0] - 2026-06-22

### Added

- **VSCode Extension** — Full-featured extension with commands, webview panels, and MCP auto-configuration
- **True Embedding Similarity** — Replaced Jaccard similarity with cosine similarity using sentence-transformers for more accurate scene change detection
- **FastAPI Server Wrapper** — REST API server for web application integration
- **Direct Video File Input** — Auto frame extraction from video files with configurable FPS
- **Cost Tracking Dashboard** — Persistent cost tracking with SQLite analytics and exportable reports
- **Async Support** — Async versions of core pipeline methods for non-blocking operations
- **Batch Processing Optimization** — Parallelized batch image processing
- **Streaming Responses** — Support for streaming from remote LLMs
- **Configuration Persistence** — YAML/TOML config files with environment variable overrides
- **Structured Logging** — JSON-formatted logging with log rotation
- **Docker Support** — Dockerfile and docker-compose for easy deployment
- **Plugin System** — Custom processor plugins for domain-specific compression
- **Multi-language Support** — Non-English text compression support

### Changed

- Upgraded selective decoding to use cosine similarity when sentence-transformers is available
- Added `use_embeddings` config option for selective decoding
- Updated README with new features and expanded architecture documentation

## [0.4.0] - 2026-06-17

### Added

- **MCP Server** — Universal Model Context Protocol server that works with Claude Desktop, Cursor, Cline, Continue.dev, Zed, and Claude Code (CLI)
- **Claude Code Skill** — Drop-in skill with `SKILL.md` plus compression scripts for automatic token reduction
- **Cursor integration** — `.cursorrules` template and MCP config
- **Continue.dev integration** — Custom commands plus MCP setup
- **OpenAI / Anthropic Function Schemas** — Ready-to-use tool definitions for custom agents
- New `integrations/` folder with detailed setup guides for each AI coding tool
- New optional install: `pip install latent-gate[mcp]`
- New `all` install extra: `pip install latent-gate[all]`

### MCP Tools Exposed

- `compress_image` — Image to ~150 token semantic payload
- `compress_text` — Long prompt compression
- `compress_conversation` — Multi-turn chat compression
- `compress_documents` — RAG document condensation
- `get_stats` — Session token savings statistics

### Changed

- Bumped development status to Beta (4)
- Updated README with MCP integration section, AI tool table, and per-provider benchmarks
- Added `mcp` to optional extras in `pyproject.toml`

## [0.3.0] - 2026-06-15

### Added

- Connection pooling via `FastClient` (~30-50% faster HTTP calls)
- Model preloading with `keep_alive` (eliminates 5-15s cold start)
- 3-tier JSON parsing (avoids slow LLM fallback 90%+ of the time)
- Parallel processing for `query_universal()` (~40% faster)
- Timing metrics in result (`timing.local_ms`, `remote_ms`, `total_ms`)
- Context manager support (`with LatentGatePipeline() as pipeline:`)

### Changed

- Optimized extraction prompts (~20% fewer output tokens)
- Shared HTTP client across all components

## [0.2.0] - 2026-06-15

### Added

- **Text Compression** — `query_text()` for compressing long prompts locally
- **Conversation Compression** — `query_conversation()` for chat history
- **RAG Document Compression** — `query_documents()` for retrieved docs
- **Universal Mode** — `query_universal()` auto-detects input type
- CLI flags: `--text`, `--text-file`, `--mode`
- New `TextProcessor` and `TextPayload` classes

## [0.1.0] - 2026-06-15

### Added

- Initial release
- Image compression via Ollama (X-Encoder plus Predictor stages)
- Remote decoders for OpenAI, Anthropic, Google, Ollama
- Selective decoding for video streams (~2.85x fewer API calls)
- Content-hash caching
- CLI plus Python API

[1.0.0]: https://github.com/KathanModh259/latent-gate/releases/tag/v1.0.0
[0.5.3]: https://github.com/KathanModh259/latent-gate/releases/tag/v0.5.3
[0.5.0]: https://github.com/KathanModh259/latent-gate/releases/tag/v0.5.0
[0.4.0]: https://github.com/KathanModh259/latent-gate/releases/tag/v0.4.0
[0.3.0]: https://github.com/KathanModh259/latent-gate/releases/tag/v0.3.0
[0.2.0]: https://github.com/KathanModh259/latent-gate/releases/tag/v0.2.0
[0.1.0]: https://github.com/KathanModh259/latent-gate/releases/tag/v0.1.0
