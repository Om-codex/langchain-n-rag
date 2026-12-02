"""Streamlit UI for the hybrid-memory chatbot."""

from pathlib import Path
import sys

# Make the package directory importable when launched from the repo root.
_PACKAGE_DIR = Path(__file__).resolve().parent
if str(_PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_DIR))

import streamlit as st
from sqlalchemy import text

from chains.chatbot import ask_with_context, get_session_history
from db.connection import SessionFactory
from memory.qdrant_memory import delete_memories_for_user


st.set_page_config(page_title="Hybrid Memory Chatbot", page_icon="🧠")
st.title("Hybrid Memory Chatbot Prototype")
st.caption("PostgreSQL short-term history + Qdrant long-term memory")

st.sidebar.header("Conversation")
user_id = st.sidebar.text_input("User ID", value="123").strip() or "123"
session_id = f"user:{user_id}"

st.sidebar.caption(f"Session: `{session_id}`")
st.sidebar.warning("Development only: this user ID is not authenticated.")


def load_rows(sid: str) -> list[dict]:
    """Read raw message rows so the UI reflects the database on every rerun."""
    with SessionFactory() as db:
        result = db.execute(
            text(
                "SELECT id, role, content, created_at "
                "FROM chat_messages WHERE session_id = :sid ORDER BY id ASC"
            ),
            {"sid": sid},
        ).mappings().all()

    rows: list[dict] = []
    for row in result:
        item = dict(row)
        item["created_at"] = str(item["created_at"])
        rows.append(item)

    return rows


def _memory_to_dict(memory: object) -> dict:
    """Return a Streamlit-safe plain dict for one used memory."""
    if isinstance(memory, dict):
        memory_type = memory.get("memory_type", "fact")
        return {
            "content": str(memory.get("content", "")),
            "memory_type": getattr(memory_type, "value", memory_type),
            "importance": int(memory.get("importance", 3)),
            "memory_key": str(memory.get("memory_key", "")),
        }

    memory_type = getattr(memory, "memory_type", "fact")
    return {
        "content": str(getattr(memory, "content", "")),
        "memory_type": getattr(memory_type, "value", memory_type),
        "importance": int(getattr(memory, "importance", 3)),
        "memory_key": str(getattr(memory, "memory_key", "")),
    }


# Reset the local view when the user switches.
if st.session_state.get("active_user_id") != user_id:
    st.session_state.active_user_id = user_id
    st.session_state.last_memory_user_id = None
    st.session_state.last_used_memories = []
    st.session_state.last_answer_question = ""
    st.session_state.show_used_memories = False
    st.rerun()

rows = load_rows(session_id)

for row in rows:
    role = "user" if row["role"] == "human" else "assistant"
    with st.chat_message(role):
        st.write(row["content"])

st.sidebar.write(f"Messages in DB: {len(rows)}")

if st.sidebar.button("Clear short-term history"):
    get_session_history(session_id).clear()
    st.rerun()

st.sidebar.caption(
    "This clears PostgreSQL messages only. Long-term memories remain."
)

st.sidebar.markdown("---")
st.sidebar.subheader("Long-term memory")
st.sidebar.caption(
    "Long-term memories are extracted after each completed turn."
)

has_last_answer = st.session_state.get("last_memory_user_id") == user_id
used_memories = [
    _memory_to_dict(memory)
    for memory in (
        st.session_state.get("last_used_memories", [])
        if has_last_answer
        else []
    )
]

if has_last_answer:
    noun = "memory" if len(used_memories) == 1 else "memories"
    st.sidebar.caption(
        f"Last answer used {len(used_memories)} long-term {noun}."
    )

if st.sidebar.button(
    "Show memories used in this answer",
    disabled=not has_last_answer,
    key="toggle_used_memories",
):
    st.session_state.show_used_memories = not st.session_state.get(
        "show_used_memories",
        False,
    )
    st.rerun()

if st.session_state.get("show_used_memories", False):
    if not has_last_answer:
        st.sidebar.info("Ask a question first to see memories used.")
    elif not used_memories:
        st.sidebar.info("No long-term memories were used for that answer.")
    else:
        used_question = st.session_state.get("last_answer_question", "")

        if used_question:
            st.sidebar.caption(f"For: {used_question}")

        for index, memory in enumerate(used_memories, start=1):
            st.sidebar.markdown(
                f"**{index}. [{memory['memory_type']}]** {memory['content']}"
            )
            st.sidebar.caption(
                f"importance={memory['importance']} · "
                f"key=`{memory['memory_key']}`"
            )

st.sidebar.markdown("---")
confirm_delete = st.sidebar.checkbox(
    "I understand this permanently deletes memories for this user."
)

if st.sidebar.button(
    "Clear long-term memories",
    disabled=not confirm_delete,
):
    try:
        deleted = delete_memories_for_user(user_id)
    except Exception as exc:
        st.sidebar.error(
            f"Could not clear long-term memories: {type(exc).__name__}"
        )
    else:
        if deleted:
            st.session_state.last_memory_user_id = None
            st.session_state.last_used_memories = []
            st.session_state.last_answer_question = ""
            st.session_state.show_used_memories = False
            st.sidebar.success(f"Deleted {deleted} long-term memories.")
        else:
            st.sidebar.info("No long-term memories found for this user.")

with st.sidebar.expander("Short-term message rows"):
    if rows:
        st.json(rows)
    else:
        st.info("No messages stored yet.")

question = st.chat_input("Ask something…")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.spinner("Thinking with history and memory…"):
        try:
            answer, context = ask_with_context(question, user_id)
        except Exception as exc:
            st.error(f"Chat failed: {type(exc).__name__}: {exc}")
            st.stop()

    st.session_state.last_memory_user_id = user_id
    st.session_state.last_answer_question = question
    st.session_state.last_used_memories = [
        _memory_to_dict(memory) for memory in context.memories
    ]
    st.session_state.show_used_memories = False

    with st.chat_message("assistant"):
        st.write(answer)

    st.rerun()
