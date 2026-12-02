"""Qdrant storage and retrieval for long-term memories."""

import logging
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

# Load package .env before config.py builds Settings.
_PACKAGE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_PACKAGE_DIR / ".env", override=True)

from config import settings

from memory.dedup import IndexedMemory
from memory.schemas import StoredMemory

logger = logging.getLogger(__name__)

COLLECTION_NAME = settings.qdrant_collection_name
VECTOR_SIZE = settings.embedding_dimensions
UPSERT_BATCH_SIZE = settings.qdrant_upsert_batch_size

DISTANCE = (
    Distance.COSINE
    if settings.qdrant_distance.lower() == "cosine"
    else Distance.DOT
)


class MemorySearchResult(BaseModel):
    """A memory returned by semantic search, with its similarity score."""

    memory: StoredMemory
    score: float


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Return a cached Qdrant Cloud client."""
    if not settings.qdrant_url:
        raise ValueError("QDRANT_URL is not configured.")

    if not settings.qdrant_api_key:
        raise ValueError("QDRANT_API_KEY is not configured.")

    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value(),
        timeout=int(settings.qdrant_timeout_seconds),
    )


def _ensure_payload_indexes(client: QdrantClient) -> None:
    """Create payload indexes needed for user-scoped filtering."""
    indexes = (
        ("metadata.user_id", PayloadSchemaType.KEYWORD),
        ("metadata.memory_type", PayloadSchemaType.KEYWORD),
        ("metadata.session_id", PayloadSchemaType.KEYWORD),
        ("metadata.superseded", PayloadSchemaType.BOOL),
    )

    for field_name, field_schema in indexes:
        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field_name,
                field_schema=field_schema,
                wait=True,
            )
            logger.info("Ensured Qdrant payload index on %s", field_name)

        except Exception as exc:
            if getattr(exc, "status_code", None) == 409:
                continue
            logger.warning(
                "Could not create payload index on %s: %s",
                field_name,
                exc,
            )


def _ensure_collection(client: QdrantClient) -> None:
    """Create the memory collection if missing, then ensure indexes."""
    if not client.collection_exists(COLLECTION_NAME):
        try:
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=VECTOR_SIZE,
                    distance=DISTANCE,
                ),
            )
            logger.info(
                "Created memory collection %s (%d-dim, %s)",
                COLLECTION_NAME,
                VECTOR_SIZE,
                DISTANCE,
            )

        except UnexpectedResponse as exc:
            if exc.status_code != 409:
                raise
            logger.info("Collection %s already exists.", COLLECTION_NAME)

    _ensure_payload_indexes(client)


def _user_filter(
    user_id: str | int,
    *,
    include_superseded: bool = False,
) -> Filter:
    """Build a filter that always scopes results to one user."""
    conditions = [
        FieldCondition(
            key="metadata.user_id",
            match=MatchValue(value=str(user_id)),
        )
    ]

    if not include_superseded:
        conditions.append(
            FieldCondition(
                key="metadata.superseded",
                match=MatchValue(value=False),
            )
        )

    return Filter(must=conditions)


def _parse_datetime(value: object) -> datetime:
    """Parse an ISO timestamp, falling back to now if malformed."""
    if not value:
        return datetime.now(timezone.utc)

    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return datetime.now(timezone.utc)


def _payload_to_stored_memory(
    payload: dict,
    point_id: object,
) -> StoredMemory | None:
    """Rebuild a StoredMemory from one Qdrant payload."""
    metadata = payload.get("metadata") or {}

    memory_id = metadata.get("memory_id") or str(point_id)
    memory_key = metadata.get("memory_key")

    if not memory_key:
        logger.warning("Skipping memory point %s: missing memory_key.", point_id)
        return None

    try:
        return StoredMemory(
            content=payload.get("page_content") or "",
            memory_type=metadata.get("memory_type", "fact"),
            importance=int(metadata.get("importance", 3)),
            memory_key=memory_key,
            evidence=list(metadata.get("evidence") or []),
            memory_id=memory_id,
            user_id=str(metadata.get("user_id", "")),
            session_id=metadata.get("session_id", ""),
            source_message_ids=[
                int(value) for value in metadata.get("source_message_ids") or []
            ],
            created_at=_parse_datetime(metadata.get("created_at")),
            updated_at=_parse_datetime(metadata.get("updated_at")),
            superseded=bool(metadata.get("superseded", False)),
        )

    except Exception as exc:
        logger.warning("Skipping malformed memory point %s: %s", point_id, exc)
        return None


def _record_to_indexed_memory(record) -> IndexedMemory | None:
    """Convert a Qdrant record with vector into IndexedMemory for dedupe."""
    memory = _payload_to_stored_memory(record.payload or {}, record.id)

    if memory is None:
        return None

    vector = record.vector or []

    # Named vectors come back as a dict; unnamed vectors as a list.
    if isinstance(vector, dict):
        vector = vector.get("default") or []

    return IndexedMemory(
        memory=memory,
        vector=[float(value) for value in vector],
    )


def _record_to_search_result(record, score: float) -> MemorySearchResult | None:
    """Convert a Qdrant search hit into MemorySearchResult."""
    memory = _payload_to_stored_memory(record.payload or {}, record.id)

    if memory is None:
        return None

    return MemorySearchResult(memory=memory, score=float(score))


def _validate_vector(vector: list[float]) -> list[float]:
    """Validate vector length and return floats."""
    values = [float(value) for value in vector]

    if len(values) != VECTOR_SIZE:
        raise ValueError(
            f"Expected {VECTOR_SIZE}-dim vector, got {len(values)}."
        )

    return values


def upsert_memory(
    client: QdrantClient,
    stored: StoredMemory,
    vector: list[float],
) -> None:
    """Upsert one memory using its deterministic ID."""
    _ensure_collection(client)

    point = PointStruct(
        id=stored.memory_id,
        vector=_validate_vector(vector),
        payload=stored.to_payload(),
    )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[point],
        wait=True,
    )

    logger.info("Upserted memory: %s", stored.memory_key)


def upsert_memories(
    client: QdrantClient,
    items: list[tuple[StoredMemory, list[float]]],
) -> None:
    """Upsert multiple memories in batches."""
    if not items:
        return

    _ensure_collection(client)

    for start in range(0, len(items), UPSERT_BATCH_SIZE):
        batch = items[start : start + UPSERT_BATCH_SIZE]

        points = [
            PointStruct(
                id=stored.memory_id,
                vector=_validate_vector(vector),
                payload=stored.to_payload(),
            )
            for stored, vector in batch
        ]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

    logger.info("Upserted %d memories.", len(items))


def get_existing_memories(
    user_id: str | int,
    *,
    memory_keys: list[str] | None = None,
    limit: int = 10_000,
) -> list[IndexedMemory]:
    """Fetch active memories for a user, optionally limited to keys."""
    client = get_qdrant_client()
    _ensure_collection(client)

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=_user_filter(user_id),
        limit=limit,
        with_payload=True,
        with_vectors=True,
    )

    memories: list[IndexedMemory] = []

    for record in points or []:
        indexed = _record_to_indexed_memory(record)
        if indexed is not None:
            memories.append(indexed)

    if memory_keys is not None:
        wanted = set(memory_keys)
        memories = [
            item for item in memories
            if item.memory.memory_key in wanted
        ]

    return memories


def search_memories(
    query_vector: list[float],
    user_id: str | int,
    *,
    k: int = 5,
    score_threshold: float = 0.75,
) -> list[MemorySearchResult]:
    """Find relevant memories for one user by vector similarity."""
    client = get_qdrant_client()
    _ensure_collection(client)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=_validate_vector(query_vector),
        query_filter=_user_filter(user_id),
        limit=k,
        score_threshold=score_threshold,
        with_payload=True,
        with_vectors=False,
        timeout=int(settings.qdrant_timeout_seconds),
    )

    results: list[MemorySearchResult] = []

    for hit in response.points:
        result = _record_to_search_result(hit, hit.score)
        if result is not None:
            results.append(result)

    return results


def delete_memories_for_user(user_id: str | int) -> int:
    """Delete all memory points for one user and return the count."""
    client = get_qdrant_client()
    _ensure_collection(client)

    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=_user_filter(user_id, include_superseded=True),
        limit=10_000,
        with_payload=False,
        with_vectors=False,
    )

    count = len(points or [])

    if count:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=_user_filter(user_id, include_superseded=True),
            wait=True,
        )
        logger.info("Deleted %d memories for user %s.", count, user_id)

    return count
