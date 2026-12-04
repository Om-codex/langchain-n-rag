"""Background processing for long-term memories."""

import logging

from concurrent.futures import (
  ThreadPoolExecutor,
  Future,
)
from langchain_core.messages import BaseMessage
from memory.context import remember_turn
from time import perf_counter

logger = logging.getLogger(__name__)

memory_executor = ThreadPoolExecutor(
  max_workers=1,
  thread_name_prefix="memory-worker",
)

def _handle_memory_result(future: Future) -> None:
  """Handle completion or failure of a memory task."""

  try:
    decisions = future.result()

    logger.info(
      "Background memory processing completed: "
      "%d decisions",
      len(decisions),
    )

  except Exception:
    logger.exception(
      "Background memory processing failed."
    )

def _process_memory(
    messages: list[BaseMessage],
    user_id: str,
    *,
    session_id: str,
    source_message_ids: list[int],
):

    start = perf_counter()

    try:
        return remember_turn(
            messages=messages,
            user_id=user_id,
            session_id=session_id,
            source_message_ids=source_message_ids,
        )

    finally:
        elapsed = perf_counter() - start

        logger.info(
            "Background memory processing took %.3f seconds",
            elapsed,
        )


def submit_memory_task(
    messages: list[BaseMessage],
    user_id: str,
    *,
    session_id: str,
    source_message_ids: list[int],
) -> Future:
    """Schedule memory processing in the background."""

    future = memory_executor.submit(
        _process_memory,
        messages=list(messages),
        user_id=user_id,
        session_id=session_id,
        source_message_ids=list(source_message_ids),
    )

    future.add_done_callback(
        _handle_memory_result
    )

    logger.info(
        "Background memory task submitted for user %s",
        user_id,
    )

    return future