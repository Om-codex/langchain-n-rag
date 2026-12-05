# Hybrid Memory Chatbot

A learning prototype that gives a LangChain chatbot two kinds of memory:

- **Short-term memory** — recent human/assistant turns stored in PostgreSQL.
- **Long-term memory** — durable facts and preferences about the user, extracted by Groq, embedded with Gemini, and stored in a separate Qdrant collection.

On every turn the chatbot combines recent history with semantically relevant long-term memories, then writes any new durable memories in the background so the answer is never blocked.

---

## Features

- **PostgreSQL chat history** through a LangChain `BaseChatMessageHistory` adapter.
- **Atomic turn persistence** — the human message and AI answer are committed together, and their database IDs are returned for later traceability.
- **Groq structured extraction** of durable memories (`fact`, `preference`, `goal`, `constraint`).
- **Gemini embeddings** (`gemini-embedding-2`, 768 dimensions, L2-normalized).
- **Qdrant semantic memory** in a separate collection, with mandatory `metadata.user_id` filtering and payload indexes.
- **History-aware query rewriting** so follow-up questions retrieve the right memories.
- **Deduplication** with `INSERT` / `SKIP_DUPLICATE` / `SUPERSEDE` decisions.
- **Token-budgeted hybrid context** that shares space between recent history and long-term memory.
- **Non-blocking background processing** for extraction, embedding, deduplication, and Qdrant writes.
- **Used-memory viewer** in the Streamlit sidebar.
- **Separate clearing actions** for short-term history and long-term memories.

---

## Architecture

```text
Question
  ↓
ask_with_context(question, user_id)
  ├─ load recent PostgreSQL history
  ├─ rewrite the search query using recent history (Groq)
  ├─ embed the rewritten query (Gemini)
  ├─ search Qdrant memories for this user
  ├─ filter + rank retrieved memories
  ├─ apply the token budget (history vs. long-term memory)
  ├─ prompt | ChatGroq → answer
  ├─ history.add_turn() → atomic PostgreSQL write
  └─ submit_memory_task() → return the answer immediately
       ↓ (background, single worker thread)
     remember_turn()
       ├─ extract durable memories (Groq structured output)
       ├─ embed each memory (Gemini)
       ├─ decide INSERT / SKIP_DUPLICATE / SUPERSEDE
       └─ upsert into Qdrant
```

Retrieval is synchronous: the answer waits for history, memories, and the LLM. Only the memory **write** path — extraction, embedding, deduplication, and upsert — runs in the background.

---

## Project structure

```text
hybrid_memory_chatbot/
  app.py                  # Streamlit UI
  config.py               # pydantic-settings configuration
  chains/
    chatbot.py            # Hybrid prompt, ask_with_context(), ask()
  db/
    connection.py         # Engine, SessionFactory, Base, init_db()
    models.py             # ChatSession, ChatMessage
    chat_history.py       # PostgresChatMessageHistory + add_turn()
  memory/
    schemas.py            # MemoryCandidate, MemoryExtraction, StoredMemory
    extractor.py          # Groq structured-output extraction
    embeddings.py         # GeminiEmbedding wrapper
    dedup.py              # Insert / skip / supersede decisions
    qdrant_memory.py      # Qdrant storage, filtered search, deletion
    query_rewriter.py     # History-aware search query rewriting
    context.py            # Hybrid context, token budget, remember_turn()
    background.py         # ThreadPoolExecutor memory worker
  tests/                  # Placeholder test files (not implemented yet)
```

---

## Setup

Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r hybrid_memory_chatbot\requirements.txt

streamlit run hybrid_memory_chatbot\app.py
```

The app uses a free-text user ID and has **no authentication**. It is a development prototype only.

### Required environment

Create `hybrid_memory_chatbot/.env` (ignored by git) with:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Chat, query rewriting, memory extraction |
| `GEMINI_API_KEY` | Long-term memory embeddings |
| `DATABASE_URL` | PostgreSQL connection string |
| `QDRANT_URL` | Qdrant Cloud URL |
| `QDRANT_API_KEY` | Qdrant API key |
| `QDRANT_COLLECTION_NAME` | Memory collection (default `hybrid_memory_gemini`) |

Optional memory tuning:

```text
MEMORY_WINDOW_SIZE=6
MEMORY_TOP_K=10
MEMORY_SCORE_THRESHOLD=0.50
MEMORY_TOKEN_BUDGET=3000
MEMORY_LONG_TERM_RATIO=0.40
```

Blank numeric values fall back to safe defaults.

---

## Current defaults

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

If `tiktoken` is unavailable, token counting falls back to an approximate character-based estimate.

---

## Major problems faced and how they were fixed

These are the significant issues found while building and validating the prototype. Minor refactors and formatting changes are intentionally omitted.

### 1. Follow-up questions retrieved the wrong memories

**Problem:** A follow-up such as “what about that?” lost the context of the previous turn. Embedding the raw question produced a poor query and retrieved irrelevant long-term memories.

**Fix:** Added `memory/query_rewriter.py`. Before embedding, Groq rewrites the latest question into a standalone search query using the last four messages. If rewriting fails, the original question is used, so retrieval degrades gracefully instead of breaking the turn.

### 2. Retrieval missed useful memories

**Problem:** The original `top_k=5` with a `0.75` similarity threshold was too strict. Many relevant memories were filtered out before the prompt saw them.

**Fix:** Raised `MEMORY_TOP_K` to `10` and lowered `MEMORY_SCORE_THRESHOLD` to `0.50`. Context size is now controlled by the token budget instead of a narrow candidate list, so recall improves without letting the prompt grow unbounded.

### 3. Recent history and long-term memories competed for space

**Problem:** Injecting all recent messages and all retrieved memories could overflow the model context or push out the information the answer actually needed.

**Fix:** Added token-budgeted context assembly in `memory/context.py`:
- reserve tokens for the current question;
- split the remaining budget between history and long-term memory;
- give long-term memory an initial 40% share;
- reallocate unused space to the other side;
- trim the lowest-value items first and drop orphaned AI messages.

### 4. Memory processing blocked the chat response

**Problem:** Extraction, embedding, deduplication, and Qdrant writes ran inline after each turn. The user waited for all of that before seeing the answer, and an external API failure could delay or break the reply.

**Fix:** Added `memory/background.py` with a single-worker `ThreadPoolExecutor`. The request path saves the turn, submits the memory job, and returns immediately. Jobs log completion, elapsed time, and failures, and memory errors fail open so the answer is still delivered.

### 5. Saving messages separately could leave incomplete turns

**Problem:** The human message and AI answer were written independently. A failure between the two writes could leave a half-saved turn, and the code had no reliable message IDs to hand to the memory worker.

**Fix:** Added `add_turn()` to `PostgresChatMessageHistory`. It inserts both messages, flushes to obtain their IDs, and commits once, so a turn is persisted atomically and the IDs can be passed to background processing.

### 6. The used-memory viewer appeared intermittently

**Problem:** The sidebar viewer depended on click-time rendering and Streamlit reruns. State could reset between reruns, Pydantic objects were not always serialization-friendly, and the viewer often looked empty even when memories had been used.

**Fix:** Made stored memories plain dictionaries, added `_memory_to_dict()`, kept a persistent `show_used_memories` flag toggled by a stable button key, and scoped the state to the active user. The viewer now shows a stable count and the memories used for the last answer.

### 7. Git state was rolled back during a push mistake

**Problem:** A manual Git sequence unintentionally moved remote branches backwards while trying to publish the project.

**Fix:** Restored `main` and `clean-main` to the last good commit, confirmed no commits were lost, aligned the local branch, and added a local pre-push guard that refuses to push a stale `main` over remote `main`. The branch now pushes with a plain `git push`.

---

## Known limitations

- All files under `tests/` are still empty placeholders.
- Background memory processing is in-process and best-effort. Queued work is lost if the process stops.
- The worker uses one thread, so memory jobs can queue behind each other.
- A newly extracted memory may not be available on the immediate next turn because extraction runs asynchronously.
- Query rewriting adds one Groq call per turn when history exists; background extraction adds another.
- `tiktoken` may be unavailable, in which case token counting is approximate.
- Streamlit accepts a free-text user ID and has no authentication.
- The used-memory viewer shows only Qdrant memories selected for the last prompt; PostgreSQL history does not appear there.

---

## Next step

Integrate the validated memory architecture into the Document Intelligence Chatbot at `C:\document-chatbot`:

- add memory tables and settings;
- resolve the user from authentication (`current_user.id`);
- load history and memories before generation;
- persist turns atomically;
- submit background memory tasks;
- keep `ChatResponse` unchanged and keep memory optional/fail-open;
- use a separate Qdrant collection from the document collection.
