# AGENTS.md — Repository Guide

This file is the working guide for humans and AI coding agents in this repository. It describes what the repo is, how the code is organised, what is already implemented, and how new work should be done.

---

## 1. Scope

This repository is primarily a **learning sandbox for LangChain**.

Top-level folders such as `1.llms`, `2.chatmodels`, `3.embeddedmodels`, `langchain-chains`, `langchain-prompts`, `langchain-retrievers`, and `langchain-vectors` contain small standalone experiments.

The active project is:

```text
hybrid_memory_chatbot/
```

Its goal is to learn and implement **hybrid memory**:

- **Short-term memory** — recent user/assistant turns stored in PostgreSQL.
- **Long-term memory** — durable user facts/preferences extracted by Groq, embedded with Gemini, and stored in a separate Qdrant collection.
- **Hybrid retrieval** — recent history + semantically relevant memories injected into a context-aware prompt.
- **Background processing** — memory extraction, embedding, deduplication, and Qdrant writes run after the answer is returned.
- **Integration** — plug the validated memory architecture into the existing Document Intelligence Chatbot at `C:\document-chatbot`.

The prototype is working end-to-end. Test coverage and document-chatbot integration are still pending.

---

## 2. Quick facts

| Item | Value |
|---|---|
| Python | 3.13.x |
| LangChain style | LCEL using `langchain-core` 1.x |
| Chat LLM | Groq (`openai/gpt-oss-120b` currently configured) |
| Query rewriting | Groq, history-aware |
| Embeddings | Gemini `gemini-embedding-2`, 768 dimensions, L2-normalized |
| Relational DB | PostgreSQL via SQLAlchemy 2.x + `psycopg` v3 |
| Vector DB | Qdrant Cloud, separate memory collection |
| UI | Streamlit |
| Config | `pydantic-settings`, values from `.env` |
| Background worker | In-process `ThreadPoolExecutor`, `max_workers=1` |
| Package root | `hybrid_memory_chatbot/` |

---

## 3. Repository map

### 3.1 Top-level

```text
C:\langchain-n-rag\
  1.llms\                     # LLM demos
  2.chatmodels\               # Chat model demos
  3.embeddedmodels\           # Embedding demos
  langchain-chains\           # Chain demos
  langchain-document-loaders\ # Loader demos
  langchain-output-parsers\   # Output parser demos
  langchain-prompts\          # Prompt/chatbot demos
  langchain-retrievers\       # Retriever demos
  langchain-runnables\        # Runnable demos
  langchain-structured-output\
  langchain-vectors\          # Vector store demos
  langchain_memory\           # Original in-memory chatbot demo
  hybrid_memory_chatbot\      # ACTIVE PROJECT
  AGENTS.md                   # Repository guide
  SECURITY.md                 # Security policy
  .env                        # Root secrets — ignored by git
  .gitignore
```

### 3.2 Active package

```text
hybrid_memory_chatbot/
  .env                       # Package secrets — ignored by git
  config.py                  # pydantic-settings Settings object
  requirements.txt           # Package dependencies
  readme.md                  # Project overview and implementation notes
  app.py                     # Streamlit UI
  chains/
    chatbot.py                # Hybrid prompt, ask_with_context(), ask()
  db/
    connection.py             # Engine, SessionFactory, Base, init_db(), get_db()
    models.py                 # ChatSession + ChatMessage ORM models
    chat_history.py           # PostgresChatMessageHistory + atomic add_turn()
  memory/
    schemas.py                # MemoryCandidate, MemoryExtraction, StoredMemory
    extractor.py              # Groq structured-output extraction chain
    embeddings.py             # GeminiEmbedding wrapper
    dedup.py                  # Insert / skip / supersede decisions
    qdrant_memory.py          # Qdrant storage, filtered search, deletion
    query_rewriter.py         # History-aware search query rewriting
    context.py                # Hybrid context, token budget, remember_turn()
    background.py             # ThreadPoolExecutor memory worker
  tests/
    test_chat_history.py      # EMPTY
    test_context_budget.py    # EMPTY
    test_dedup.py             # EMPTY
    test_extraction.py        # EMPTY
    test_integration.py       # EMPTY
```

---

## 4. Current implementation status

| Phase | Status | Notes |
|---|---|---|
| Phase 1 — Short-term memory | **Implemented** | PostgreSQL history, session adapter, Streamlit UI |
| Phase 2 — Extraction + embeddings + schemas | **Implemented** | `schemas.py`, `extractor.py`, `embeddings.py`, `dedup.py` |
| Phase 3 — Qdrant semantic memory | **Implemented** | Separate collection, payload indexes, user-filtered search, delete |
| Phase 4 — Hybrid context + wiring | **Implemented** | Query rewriting, token budget, hybrid prompt, used-memory viewer |
| Phase 4.5 — Background memory processing | **Implemented** | Non-blocking extraction/embedding/dedup/upsert via `ThreadPoolExecutor` |
| Phase 5 — Tests/evaluation | **Not implemented** | Test files are still empty placeholders |
| Phase 6 — Integration into document-chatbot | **Not started** | See section 10.2 |

---

## 5. Architecture

```text
.env
  ↓
config.py  → settings
  ↓
db/connection.py  → engine, SessionFactory, Base, init_db()
  ↓
db/models.py  → chat_sessions, chat_messages
  ↓
db/chat_history.py  → LangChain ↔ Postgres adapter + add_turn()
  ↓
chains/chatbot.py
  ├─ build_context()
  │    ├─ load recent PostgreSQL history
  │    ├─ memory/query_rewriter.py → history-aware search query
  │    ├─ memory/embeddings.py → Gemini query embedding
  │    ├─ memory/qdrant_memory.py → user-filtered similarity search
  │    └─ memory/context.py → dedupe, rank, token budget
  ├─ prompt | ChatGroq → answer
  ├─ history.add_turn() → atomic PostgreSQL persistence
  └─ memory/background.py → submit_memory_task()
       ↓
     memory/context.py → remember_turn()
       ├─ memory/extractor.py → Groq structured extraction
       ├─ memory/embeddings.py → Gemini memory embeddings
       ├─ memory/dedup.py → INSERT / SKIP / SUPERSEDE
       └─ memory/qdrant_memory.py → upsert
  ↑
app.py  → Streamlit UI
```

---

## 6. Data flow

### 6.1 Synchronous chat turn

1. User submits a question in `app.py`.
2. `app.py` calls `ask_with_context(question, user_id)`.
3. `ask_with_context()` derives `session_id = user:{user_id}`.
4. `build_context()` loads the latest PostgreSQL messages.
5. `memory/query_rewriter.py` rewrites the question using recent history so follow-up questions keep their context.
6. The rewritten query is embedded with Gemini.
7. `memory/qdrant_memory.py` searches the memory collection with a mandatory `metadata.user_id` filter and excludes superseded memories.
8. Retrieved memories are filtered against recent history and the current question, then ranked by importance and similarity score.
9. `memory/context.py` applies the token budget, splitting space between short-term history and long-term memories.
10. The prompt receives system rules, formatted memories, recent history, and the current question.
11. Groq generates the answer.
12. `history.add_turn()` atomically saves the human message and AI answer in one transaction.
13. The completed recent messages and their database IDs are submitted to the background memory worker.
14. `ask_with_context()` returns the answer without waiting for memory extraction.

### 6.2 Background memory turn

1. `memory/background.py` receives the recent messages, user ID, session ID, and source message IDs.
2. `remember_turn()` extracts durable candidates with Groq structured output.
3. Each candidate is embedded with Gemini.
4. Existing memories for the same user and memory keys are loaded from Qdrant.
5. `memory/dedup.py` decides:
   - `INSERT` for a new memory.
   - `SKIP_DUPLICATE` for a near-identical memory.
   - `SUPERSEDE` when the same memory key has changed.
6. New or updated memories are upserted into Qdrant.
7. Completion, elapsed time, and failures are logged.

### 6.3 Current memory defaults

| Setting | Default | Meaning |
|---|---:|---|
| `MEMORY_WINDOW_SIZE` | `6` | Recent messages loaded for context/extraction |
| `MEMORY_TOP_K` | `10` | Maximum Qdrant memory candidates |
| `MEMORY_SCORE_THRESHOLD` | `0.50` | Minimum similarity for retrieval |
| `MEMORY_TOKEN_BUDGET` | `3000` | Total context budget |
| `MEMORY_LONG_TERM_RATIO` | `0.40` | Initial share reserved for long-term memory |
| Dedupe threshold | `0.92` | Duplicate/supersede similarity threshold |
| Embedding dimensions | `768` | Gemini embedding size |
| Query rewrite history | `4` | Recent messages used by the rewriter |
| Extraction window | `6` | Recent messages used for extraction |

If `tiktoken` is unavailable, token counting falls back to an approximate character-based estimate.

---

## 7. Environment and configuration

### 7.1 Loading rules

- `config.py` defines `BASE_DIR` as the **repo root**, so its built-in `env_file` points to `C:\langchain-n-rag\.env`.
- Several modules explicitly load the package `.env` before importing `config.py`:
  - `db/connection.py`
  - `memory/extractor.py`
  - `memory/embeddings.py`
  - `memory/qdrant_memory.py`
- Package `.env` is loaded with `override=True`, so package values win.
- Empty `MEMORY_*` numeric placeholders are converted to `None`; the code then uses safe defaults.

### 7.2 Variables currently used

| Variable | Config field | Used by | Notes |
|---|---|---|---|
| `GROQ_API_KEY` | `groq_api_key` | Chat, query rewriting, extraction | Required |
| `LLM_MODEL` | `llm_model` | Chat + query rewriting + extraction | Currently `openai/gpt-oss-120b` |
| `GEMINI_API_KEY` | `gemini_api_key` | Memory embeddings | Required for long-term memory |
| `DATABASE_URL` | `database_url` | `db/connection.py` | Prefer Postgres; SQLite fallback exists for tests |
| `QDRANT_URL` | `qdrant_url` | `memory/qdrant_memory.py` | Qdrant Cloud URL |
| `QDRANT_API_KEY` | `qdrant_api_key` | `memory/qdrant_memory.py` | Secret |
| `QDRANT_COLLECTION_NAME` | `qdrant_collection_name` | `memory/qdrant_memory.py` | Default `hybrid_memory_gemini` |
| `MEMORY_WINDOW_SIZE` | `memory_window_size` | `memory/context.py` | Blank means default |
| `MEMORY_TOP_K` | `memory_top_k` | `memory/context.py` | Blank means default |
| `MEMORY_SCORE_THRESHOLD` | `memory_score_threshold` | `memory/context.py` | Blank means default |
| `MEMORY_TOKEN_BUDGET` | `memory_token_budget` | `memory/context.py` | Blank means default |
| `MEMORY_LONG_TERM_RATIO` | `memory_long_term_ratio` | `memory/context.py` | Clamped to `0.0–1.0` |

---

## 8. Setup and commands

Run commands from the repo root unless stated otherwise.

```powershell
# Create / activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r hybrid_memory_chatbot\requirements.txt

# Run the hybrid-memory UI
streamlit run hybrid_memory_chatbot\app.py

# Run tests (currently placeholders)
pytest hybrid_memory_chatbot\tests
```

Notes:

- `requirements.txt` contains both `psycopg` and `psycopg[binary]`. Prefer `psycopg[binary]`.
- `streamlit` and `psycopg` must be installed in the environment actually running the app.
- Background memory logs use the `memory-worker` thread name.
- The placeholder files under `hybrid_memory_chatbot/tests/` are all empty.

---

## 9. Coding conventions

- Use **4-space indentation** in new code. Some older files use 2 spaces; do not spread that style to new files.
- Prefer SQLAlchemy 2.x typed style: `Mapped[...]`, `mapped_column(...)`, `sessionmaker`.
- Use `with SessionFactory() as db:` for short DB operations.
- Always commit explicitly with `db.commit()` after writes.
- Save a complete chat turn with `history.add_turn()` so human and AI rows commit atomically and source message IDs are available.
- Keep external API calls behind small wrapper functions:
  - `get_extraction_chain()`
  - `get_embedding_model()`
  - `get_query_rewriter()`
  - `get_qdrant_client()`
- Use `lru_cache(maxsize=1)` for expensive client construction.
- Use Pydantic models for anything crossing an LLM boundary.
- Never put secrets, API keys, or full user messages in log output.
- Prefer explicit parameter names for provider clients:
  - Groq: `model_name`, `groq_api_key`, `request_timeout`
  - Gemini: `output_dimensionality`
- Keep user isolation explicit: `session_id = f"user:{user_id}"` and mandatory `user_id` filters in Qdrant.
- Keep the chat request path non-blocking for memory writes: use `submit_memory_task()` instead of calling `remember_turn()` inline.
- Memory failures must fail open: log the error and still answer the user.

---

## 10. Phase implementation playbook

### 10.1 Phase 5 — tests

Fill the empty test files:

- `test_chat_history.py` — CRUD and atomic `add_turn()` for Postgres/SQLite.
- `test_extraction.py` — schema validation and empty extraction.
- `test_dedup.py` — insert / skip / supersede / user isolation.
- `test_context_budget.py` — token budget, long-term ratio, trimming, orphan AI removal.
- `test_integration.py` — marked integration, skipped without credentials, isolated data.

### 10.2 Phase 6 — integration into `C:\document-chatbot`

Target files:

| File | Change |
|---|---|
| `config/settings.py` | Add memory flags, budgets, and background-processing settings; require Postgres for memory |
| `database/models.py` + `init_db.py` | Add/init memory tables |
| `schemas/chat.py` | Optional `session_id`; default `user:{current_user.id}` |
| `api/routes/chat.py` | Pass authenticated user ID into memory-aware service |
| `services/chat_service.py` | Load history/memories before generation; persist turn atomically; submit background memory task |
| `chains/qa_chain.py` | Accept `history` and `memories` inputs |
| `chains/prompt_template.py` | Add memory/history sections and precedence rules |
| `frontend/js/app.js` | No new session UI needed for one-session-per-user; clarify clear-chat semantics |

Rules:

- Keep `ChatResponse` unchanged so the existing frontend is not broken.
- Use `current_user.id`, not a client-supplied user ID.
- Memory must be optional and fail-open.
- Documents win for factual answers; memories are for personalisation.
- Use a separate Qdrant collection from the document collection.
- Do not block the chat response on memory extraction; use the background worker pattern.

---

## 11. Git workflow

- Current working branch: `clean-main`.
- `clean-main` tracks `origin/main`; this repo uses `push.default = upstream`.
- Normal workflow from `clean-main`:

```powershell
git add -- <files>
git commit -m "message"
git push
```

- The local pre-push hook refuses to push a stale local `main` over remote `main`.
- Remote branches used: `origin/clean-main` and `origin/main`.
- Commits are often made **one file at a time** for learning clarity.
- Never commit:
  - `.env`
  - `hybrid_memory_chatbot/.env`
  - `__pycache__/`
  - API keys, credentials, database dumps, or personal chat data
- Check `git status` before committing.
- Prefer explicit paths: `git add -- <file>` instead of `git add -A`.

---

## 12. Do / Don't

### Do

- Read the existing file before editing it.
- Explain new concepts when asked.
- Verify with a small offline test before committing when practical.
- Keep the chat path responsive; background memory work must not block answers.
- Use typed Pydantic/SQLAlchemy structures.
- Treat user memories as sensitive personal data.
- Keep short-term and long-term clearing actions separate.
- Preserve exact retrieved-memory context for the used-memory viewer.

### Don't

- Don't hardcode secrets.
- Don't import from `C:\document-chatbot` across repos; vendor/adapt code instead.
- Don't reuse the document Qdrant collection for memories.
- Don't expose the Streamlit app publicly without authentication.
- Don't let extraction run on empty/irrelevant turns without a guard.
- Don't change `ChatResponse` in document-chatbot during Phase 6.
- Don't call `remember_turn()` inline on the request path.

---

## 13. Known gaps and gotchas

- All files under `hybrid_memory_chatbot/tests/` are still empty placeholders.
- Background memory processing is in-process and best-effort. Queued work is lost if the process stops.
- The worker uses one thread, so memory jobs can queue behind each other.
- A newly extracted memory may not be available on the immediate next turn because extraction runs asynchronously.
- Query rewriting adds a Groq call per turn when history exists; background extraction adds another Groq call.
- `tiktoken` may be unavailable; token counting then uses an approximate fallback.
- `app.py` accepts a free-text user ID and has **no authentication** — development only.
- The used-memory viewer shows only Qdrant memories selected for the last prompt; facts from PostgreSQL history do not appear there.
- `MEMORY_QDRANT_COLLECTION` in the package `.env` is unused and misspelled; the active setting is `QDRANT_COLLECTION_NAME`.
- `AGENTS.md` and `SECURITY.md` are repository docs but may still be untracked.
- `__pycache__` directories are untracked and should not be committed.
