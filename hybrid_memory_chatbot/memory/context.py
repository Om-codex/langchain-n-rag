"""Token-budgeted hybrid context assembly for the chat chain."""

import logging
from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select

from config import settings
from db.connection import SessionFactory
from db.models import ChatMessage
from memory.dedup import DedupResult, IndexedMemory, decide_memory
from memory.embeddings import get_embedding_model
from memory.extractor import extract_memories
from memory.qdrant_memory import (
    get_existing_memories,
    get_qdrant_client,
    search_memories,
    upsert_memories,
)
from memory.schemas import StoredMemory
from memory.query_rewriter import rewrite_query

logger = logging.getLogger(__name__)


def _coerce_int(value: object, default: int) -> int:
    """Return an int, falling back to default for empty/invalid values."""
    if value in (None, ""):
        return default

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: object, default: float) -> float:
    """Return a float, falling back to default for empty/invalid values."""
    if value in (None, ""):
        return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


DEFAULT_WINDOW_SIZE = 6
DEFAULT_TOP_K = 10
DEFAULT_SCORE_THRESHOLD = 0.50
DEFAULT_TOKEN_BUDGET = 3000
MESSAGE_TOKEN_OVERHEAD = 4
DEFAULT_LONG_TERM_RATIO = 0.40

WINDOW_SIZE = _coerce_int(
    getattr(settings, "memory_window_size", None),
    DEFAULT_WINDOW_SIZE,
)
TOP_K = _coerce_int(
    getattr(settings, "memory_top_k", None),
    DEFAULT_TOP_K,
)
SCORE_THRESHOLD = _coerce_float(
    getattr(settings, "memory_score_threshold", None),
    DEFAULT_SCORE_THRESHOLD,
)
TOKEN_BUDGET = _coerce_int(
    getattr(settings, "memory_token_budget", None),
    DEFAULT_TOKEN_BUDGET,
)
LONG_TERM_RATIO = _coerce_float(
    getattr(settings, "memory_long_term_ratio", None),
    DEFAULT_LONG_TERM_RATIO,
)

LONG_TERM_RATIO = max(
    0.0,
    min(1.0, LONG_TERM_RATIO),
)

class MemoryContext(BaseModel):
    """Token-budgeted inputs for the hybrid prompt."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    history: list[BaseMessage]
    memories: list[StoredMemory]
    question: str
    memories_text: str
    token_count: int

    def as_prompt_inputs(self) -> dict[str, Any]:
        """Return the exact input keys expected by the Phase 4 prompt."""
        return {
            "history": self.history,
            "memories": self.memories_text,
            "question": self.question,
        }


def session_id_for(user_id: str | int) -> str:
    """Return the one-session-per-user ID used across the project."""
    return f"user:{user_id}"


def _row_to_message(row: ChatMessage) -> BaseMessage:
    """Convert one database row into a LangChain message."""
    if row.role == "human":
        return HumanMessage(content=row.content)
    if row.role == "ai":
        return AIMessage(content=row.content)
    if row.role == "system":
        return SystemMessage(content=row.content)

    # Defensive fallback for unexpected role values.
    return HumanMessage(content=row.content)


def load_recent_rows(
    session_id: str,
    limit: int = WINDOW_SIZE,
) -> list[ChatMessage]:
    """Load the latest message rows, returned in chronological order."""
    if limit <= 0:
        return []

    with SessionFactory() as db:
        rows = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
        ).all()

    return list(reversed(rows))


def load_recent_messages(
    session_id: str,
    window_size: int = WINDOW_SIZE,
) -> list[BaseMessage]:
    """Load recent LangChain messages for a session."""
    return [
        _row_to_message(row)
        for row in load_recent_rows(session_id, window_size)
    ]


def format_history(messages: list[BaseMessage]) -> str:
    """Render messages as a readable transcript."""
    lines: list[str] = []

    for message in messages:
        if message.type == "human":
            role = "User"
        elif message.type == "ai":
            role = "Assistant"
        else:
            role = "System"

        content = (
            message.content
            if isinstance(message.content, str)
            else str(message.content)
        )
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def format_memories(memories: list[StoredMemory]) -> str:
    """Render memories as short numbered lines for the prompt."""
    lines: list[str] = []

    for index, memory in enumerate(memories, start=1):
        memory_type = getattr(memory.memory_type, "value", memory.memory_type)
        lines.append(f"{index}. [{memory_type}] {memory.content}")

    return "\n".join(lines)


def _safe_error_message(exc: Exception) -> str:
    """Return a short error string without user text or secrets."""
    return f"{type(exc).__name__}: {str(exc)[:200]}"


@lru_cache(maxsize=1)
def _get_encoding():
    """Return a cached tiktoken encoding, or None if unavailable."""
    try:
        import tiktoken
    except ImportError:
        logger.info("tiktoken is not installed; using approximate token counting.")
        return None

    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        logger.warning(
            "tiktoken encoding unavailable: %s",
            _safe_error_message(exc),
        )
        return None


def count_tokens(text: str) -> int:
    """Count tokens exactly with tiktoken, or approximately as a fallback."""
    if not text:
        return 0

    encoding = _get_encoding()

    if encoding is not None:
        return len(encoding.encode(text))

    # Rough heuristic: about 4 characters per token for English text.
    return max(1, len(text) // 4)


def count_message_tokens(messages: list[BaseMessage]) -> int:
    """Count formatted history tokens plus a small per-message overhead."""
    return (
        count_tokens(format_history(messages))
        + MESSAGE_TOKEN_OVERHEAD * len(messages)
    )


def _normalize_text(text: object) -> str:
    """Lowercase and collapse whitespace for simple comparison."""
    return " ".join(str(text).lower().split())


def _is_duplicate(memory: StoredMemory, haystack: str) -> bool:
    """Return True if a memory is superseded or already stated in context."""
    if memory.superseded:
        return True

    content = _normalize_text(memory.content)
    return bool(content) and content in haystack

def apply_token_budget(
    history: list[BaseMessage],
    memories: list[StoredMemory],
    question: str,
    token_budget: int = TOKEN_BUDGET,
    long_term_ratio: float = LONG_TERM_RATIO,
) -> tuple[list[BaseMessage], list[StoredMemory], int]:

    """Allocate tokens between short-term and long-term memory."""

    token_budget = max(0, int(token_budget))
    long_term_ratio = max(0.0, min(1.0, long_term_ratio))

    # Avoid modifying the original lists.
    history = list(history)
    memories = list(memories)

    # 1. Reserve tokens for the current question.
    question_tokens = count_tokens(question)

    available_tokens = max(
        0,
        token_budget - question_tokens,
    )

    # 2. Calculate initial allocations.
    long_term_budget = int(
        available_tokens * long_term_ratio
    )

    short_term_budget = (
        available_tokens - long_term_budget
    )

    # 3. Calculate actual token requirements.
    history_tokens = count_message_tokens(history)

    memory_tokens = count_tokens(
        format_memories(memories)
    )

    # 4. Reallocate unused short-term tokens.
    if history_tokens < short_term_budget:

        unused = short_term_budget - history_tokens

        long_term_budget += unused
        short_term_budget -= unused

    # 5. Reallocate unused long-term tokens.
    if memory_tokens < long_term_budget:

        unused = long_term_budget - memory_tokens

        short_term_budget += unused
        long_term_budget -= unused

    # 6. Trim oldest short-term messages.
    while history and history_tokens > short_term_budget:

        history.pop(0)

        history_tokens = count_message_tokens(history)

    # Avoid starting the history with an orphan AI response.
    while history and history[0].type == "ai":

        history.pop(0)

    history_tokens = count_message_tokens(history)

    # 7. Give newly freed history tokens to long-term memory.
    unused_history_tokens = max(
        0,
        short_term_budget - history_tokens,
    )

    long_term_budget += unused_history_tokens

    # 8. Remove least relevant memories.
    while memories and memory_tokens > long_term_budget:

        memories.pop()

        memory_tokens = count_tokens(
            format_memories(memories)
        )

    # 9. Calculate final token usage.
    total_tokens = (
        question_tokens
        + history_tokens
        + memory_tokens
    )

    if total_tokens > token_budget:
        logger.warning(
            "Question exceeds context budget: %d > %d",
            total_tokens,
            token_budget,
        )

    logger.info(
        "Context tokens: question=%d history=%d "
        "memories=%d total=%d budget=%d",
        question_tokens,
        history_tokens,
        memory_tokens,
        total_tokens,
        token_budget,
    )

    return history, memories, total_tokens

def build_context(
    question: str,
    user_id: str | int,
    *,
    session_id: str | None = None,
    window_size: int = WINDOW_SIZE,
    top_k: int = TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    token_budget: int = TOKEN_BUDGET,
) -> MemoryContext:
    """Build history + memories + question within a token budget."""
    sid = session_id or session_id_for(user_id)

    window_size = max(0, int(window_size))
    top_k = max(0, int(top_k))
    token_budget = max(0, int(token_budget))
    score_threshold = float(score_threshold)

    # 1. Short-term memory: recent PostgreSQL messages.
    try:
        history = load_recent_messages(sid, window_size)
    except Exception as exc:
        logger.warning(
            "Could not load recent history: %s",
            _safe_error_message(exc),
        )
        history = []

    # 2. Long-term memory: semantic search in Qdrant.
    ranked: list[tuple[StoredMemory, float]] = []

    if top_k:
        try:
            # Generate a context-aware search query.
            search_query = rewrite_query(
                question=question,
                history=history,
                max_history=4,
            )

            # Generate embedding using the rewritten query.
            query_vector = get_embedding_model().embed_query(
                search_query
            )
            hits = search_memories(
                query_vector,
                str(user_id),
                k=top_k,
                score_threshold=score_threshold,
            )
            logger.info(
                "Retrieved %d long-term memory candidates.",
                len(hits),
            )
            haystack = _normalize_text(
                f"{format_history(history)}\n{question}"
            )

            ranked = [
                (hit.memory, hit.score)
                for hit in hits
                if not _is_duplicate(hit.memory, haystack)
            ]

            # Important memories first; score breaks ties.
            ranked.sort(
                key=lambda item: (item[0].importance, item[1]),
                reverse=True,
            )

        except Exception as exc:
            logger.warning(
                "Memory retrieval failed: %s",
                _safe_error_message(exc),
            )
            ranked = []

    # Extract ranked memory objects.
    memories = [
        memory for memory, _ in ranked
    ]

    # 4. Apply dynamic token allocation.
    history, memories, total = apply_token_budget(
        history=history,
        memories=memories,
        question=question,
        token_budget=token_budget,
        long_term_ratio=LONG_TERM_RATIO,
    )

    # 5. Format the final selected memories.
    memories_text = format_memories(memories)

    logger.info(
        "Final context: %d history messages, "
        "%d long-term memories, %d tokens.",
        len(history),
        len(memories),
        total,
    )

    # 6. Return the final context.
    return MemoryContext(
        history=history,
        memories=memories,
        question=question,
        memories_text=memories_text,
        token_count=total,
    )


def remember_turn(
    messages: list[BaseMessage],
    user_id: str | int,
    *,
    session_id: str | None = None,
    source_message_ids: list[int] | None = None,
) -> list[DedupResult]:
    """Extract, embed, deduplicate, and store memories from a finished turn."""
    sid = session_id or session_id_for(user_id)

    max_recent = max(0, WINDOW_SIZE)
    recent = messages[-max_recent:] if max_recent else []

    if not recent:
        return []

    # 1. Extract durable candidates with Groq.
    try:
        candidates = extract_memories(recent)
    except Exception as exc:
        logger.warning(
            "Memory extraction failed: %s",
            _safe_error_message(exc),
        )
        return []

    if not candidates:
        return []

    # 2. Find source DB row IDs when the caller did not provide them.
    if source_message_ids is None:
        try:
            source_message_ids = [
                row.id
                for row in load_recent_rows(sid, len(recent))
            ]
        except Exception as exc:
            logger.warning(
                "Could not load source message IDs: %s",
                _safe_error_message(exc),
            )
            source_message_ids = []

    # 3. Embed -> dedupe -> upsert.
    try:
        vectors = get_embedding_model().embed_documents(
            [candidate.content for candidate in candidates]
        )

        existing = get_existing_memories(
            str(user_id),
            memory_keys=[candidate.memory_key for candidate in candidates],
        )

        decisions: list[DedupResult] = []
        to_upsert: list[tuple[StoredMemory, list[float]]] = []

        for candidate, vector in zip(candidates, vectors):
            try:
                decision = decide_memory(
                    candidate,
                    user_id=str(user_id),
                    session_id=sid,
                    source_message_ids=source_message_ids,
                    candidate_vector=vector,
                    existing=existing,
                )
            except Exception as exc:
                logger.warning(
                    "Memory dedupe failed for one candidate: %s",
                    _safe_error_message(exc),
                )
                continue

            decisions.append(decision)

            if decision.memory is not None:
                to_upsert.append((decision.memory, vector))

                # Prevent two candidates in the same batch from duplicating.
                existing.append(
                    IndexedMemory(
                        memory=decision.memory,
                        vector=vector,
                    )
                )

        if to_upsert:
            upsert_memories(get_qdrant_client(), to_upsert)
            logger.info(
                "Stored %d memories for user %s.",
                len(to_upsert),
                user_id,
            )

        return decisions

    except Exception as exc:
        logger.warning(
            "Memory write-back failed: %s",
            _safe_error_message(exc),
        )
        return []
