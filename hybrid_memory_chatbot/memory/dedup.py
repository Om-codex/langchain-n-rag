"""Deduplication decisions for extracted long-term memories."""

import uuid
from enum import Enum

from pydantic import BaseModel

from memory.schemas import MemoryCandidate, StoredMemory

# Fixed namespace so the same user + key always maps to the same UUID.
_MEMORY_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-000000000002")


class DedupDecision(str, Enum):
    """What the caller should do with a candidate memory."""

    INSERT = "insert"
    SKIP_DUPLICATE = "skip_duplicate"
    SUPERSEDE = "supersede"


class IndexedMemory(BaseModel):
    """One existing memory plus its vector, as returned by Qdrant."""

    memory: StoredMemory
    vector: list[float]


class DedupResult(BaseModel):
    """The decision and the memory to write, if any."""

    decision: DedupDecision
    memory: StoredMemory | None = None
    replaced_memory_id: str | None = None
    score: float | None = None
    reason: str = ""


def make_memory_id(user_id: str, memory_key: str) -> str:
    """Return a deterministic UUID for a user's memory key."""
    return str(uuid.uuid5(_MEMORY_NAMESPACE, f"{user_id}:{memory_key}"))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Return cosine similarity in [-1, 1]; 1 means same direction."""
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimensions.")

    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot / (left_norm * right_norm)


def _build_stored_memory(
    candidate: MemoryCandidate,
    *,
    user_id: str,
    session_id: str,
    source_message_ids: list[int],
    memory_id: str,
) -> StoredMemory:
    """Convert an LLM candidate into a persistable memory."""
    return StoredMemory(
        **candidate.model_dump(),
        memory_id=memory_id,
        user_id=user_id,
        session_id=session_id,
        source_message_ids=source_message_ids,
    )


def decide_memory(
    candidate: MemoryCandidate,
    *,
    user_id: str,
    session_id: str,
    source_message_ids: list[int],
    candidate_vector: list[float],
    existing: list[IndexedMemory],
    duplicate_threshold: float = 0.92,
) -> DedupResult:
    """Decide whether to insert, skip, or supersede a candidate memory."""
    memory_id = make_memory_id(user_id, candidate.memory_key)

    new_memory = _build_stored_memory(
        candidate,
        user_id=user_id,
        session_id=session_id,
        source_message_ids=source_message_ids,
        memory_id=memory_id,
    )

    # Only active memories for this user matter.
    active = [
        item
        for item in existing
        if not item.memory.superseded and item.memory.user_id == user_id
    ]

    # 1. Same memory_key: strongest signal. Reuse the deterministic ID.
    same_key = [
        item for item in active
        if item.memory.memory_key == candidate.memory_key
    ]

    if same_key:
        best = max(
            same_key,
            key=lambda item: cosine_similarity(candidate_vector, item.vector),
        )
        score = cosine_similarity(candidate_vector, best.vector)

        if score >= duplicate_threshold:
            return DedupResult(
                decision=DedupDecision.SKIP_DUPLICATE,
                reason="same memory_key and near-identical content",
                score=score,
            )

        return DedupResult(
            decision=DedupDecision.SUPERSEDE,
            memory=new_memory,
            replaced_memory_id=best.memory.memory_id,
            score=score,
            reason="same memory_key with changed content",
        )

    # 2. Different key, but semantically almost identical.
    if active:
        best = max(
            active,
            key=lambda item: cosine_similarity(candidate_vector, item.vector),
        )
        score = cosine_similarity(candidate_vector, best.vector)

        if score >= duplicate_threshold:
            return DedupResult(
                decision=DedupDecision.SKIP_DUPLICATE,
                reason="semantically near-duplicate memory",
                score=score,
            )

    # 3. Genuinely new memory.
    return DedupResult(
        decision=DedupDecision.INSERT,
        memory=new_memory,
        reason="no duplicate found",
    )