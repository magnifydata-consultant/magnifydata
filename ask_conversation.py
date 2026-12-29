"""
ask_conversation.py -- (roadmap N6; Build B, decided B1-B3).
The user: "Build it with the recommended choices". Ask as a conversation.

A follow-up ("and only 2025?") means nothing on its own: Layer 3 searches the catalog with the question's words, so
the earlier questions must be in it. With earlier turns, the new question is first REWRITTEN -- one short call to the
workspace's SQL model -- into a question that stands on its own; the usual pipeline (layer5_execution.run) then answers
that question, unchanged (C1 a). The call is made whenever there are earlier turns (C3 a): the model returns a question
that already stands on its own as it is.

What the model is sent about an earlier turn (B1): the question, how it was understood, the SQL, the result's column
NAMES and its row count -- never a value of an answer. The person's last 5 turns are kept (B2) in `ask_turn`, per
person, until "New chat" (B3). If the rewrite fails or comes back as something that is not one question, the
question is answered on its own and the answer says so.

Open edition (Ask is open).
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

import chat_llm
import database
import layer5_execution

logger = logging.getLogger("byod.ask_conversation")

KEEP = 5                    # B2: the last 5 turns
MAX_QUESTION = 500          # a rewritten question longer than this is not one question
FALLBACK_NOTE = "Answered on its own: the earlier questions could not be used."

_SYSTEM = (
    "You rewrite the newest question of a conversation about a company's data so that it stands on its own.\n"
    "Use the earlier questions only to fill in what the newest one leaves out (the subject, a filter, a grouping, a "
    "period). Keep the person's meaning; add nothing the conversation does not say. If the newest question already "
    "stands on its own, return it unchanged.\n"
    "Answer with the rewritten question only: one line, no quotes, no explanation."
)


def _rows_phrase(n: Optional[int]) -> str:
    if n is None:
        return ""
    return f" ({n} row{'' if n == 1 else 's'})"


def history(tenant_id: str, person: str) -> List[Dict[str, Any]]:
    """The person's remembered turns, oldest first (at most KEEP)."""
    return database.fetch_all(
        "SELECT * FROM (SELECT * FROM ask_turn WHERE tenant_id = :t AND person = :p ORDER BY asked_at DESC, "
        "turn_id DESC LIMIT :k) x ORDER BY asked_at, turn_id", {"t": tenant_id, "p": person, "k": KEEP})


def clear(tenant_id: str, person: str) -> None:
    """'New chat': the person's own turns are deleted (B3)."""
    database.execute("DELETE FROM ask_turn WHERE tenant_id = :t AND person = :p", {"t": tenant_id, "p": person})


def _prompt(turns: List[Dict[str, Any]], question: str) -> str:
    lines = ["Earlier in this conversation (oldest first):"]
    for i, t in enumerate(turns, 1):
        lines.append(f"{i}. Asked: {t['question']}")
        if t.get("understood_as"):
            lines.append(f"   Understood as: {t['understood_as']}")
        if t.get("sql_text"):
            lines.append(f"   SQL: {t['sql_text']}")
        if t.get("column_names"):
            lines.append(f"   Result columns: {t['column_names']}{_rows_phrase(t.get('row_count'))}")
        elif t.get("status") and t["status"] != "success":
            lines.append("   Not answered.")
    lines.append("")
    lines.append(f"Newest question: {question}")
    return "\n".join(lines)


def _same(a: str, b: str) -> bool:
    norm = lambda s: re.sub(r"[\s?.!]+$", "", re.sub(r"\s+", " ", s.strip())).casefold()  # noqa: E731
    return norm(a) == norm(b)


def rewrite(tenant_id: str, question: str, turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    """{'question': what the pipeline answers, 'changed': bool, 'note': None or FALLBACK_NOTE}."""
    try:
        res = chat_llm.call_sql_agent_chat(tenant_id, _SYSTEM, _prompt(turns, question), max_tokens=200,
                                           temperature=0.0)
        text = (res.get("text") or "").strip().strip('"').strip("'").strip()
    except Exception:  # noqa: BLE001 -- the question is still answered, on its own
        logger.warning("The follow-up could not be rewritten; answering it on its own.", exc_info=True)
        return {"question": question, "changed": False, "note": FALLBACK_NOTE}
    if not text or "\n" in text or len(text) > MAX_QUESTION:
        logger.warning("The rewrite was not one question (%d characters); answering on its own.", len(text))
        return {"question": question, "changed": False, "note": FALLBACK_NOTE}
    if _same(text, question):
        return {"question": question, "changed": False, "note": None}
    return {"question": text, "changed": True, "note": None}


def _record(tenant_id: str, person: str, question: str, understood_as: Optional[str], result: Dict[str, Any]) -> None:
    columns = result.get("columns")
    database.execute(
        "INSERT INTO ask_turn (tenant_id, person, question, understood_as, sql_text, column_names, row_count, status) "
        "VALUES (:t, :p, :q, :u, :s, :c, :n, :st)",
        {"t": tenant_id, "p": person, "q": question, "u": understood_as,
         "s": result.get("generated_sql") or result.get("executed_sql"),
         "c": ", ".join(str(c) for c in columns) if isinstance(columns, list) and columns else None,
         "n": result.get("row_count") if isinstance(result.get("row_count"), int) else None,
         "st": result.get("status")})
    database.execute(   # B2: only the last KEEP are kept
        "DELETE FROM ask_turn WHERE tenant_id = :t AND person = :p AND turn_id NOT IN (SELECT turn_id FROM ask_turn "
        "WHERE tenant_id = :t AND person = :p ORDER BY asked_at DESC, turn_id DESC LIMIT :k)",
        {"t": tenant_id, "p": person, "k": KEEP})


def ask(tenant_id: str, question: str, role: str = "analyst", person: Optional[str] = None,
        reading: Any = None) -> Dict[str, Any]:
    """One turn: rewrite with the person's earlier turns (when there are any), answer, remember. Without a person
    (no one signed in) the question is answered on its own and nothing is remembered.
    `reading` -- the reading chosen after Ask asked back; the question is asked again as it was
    (the earlier turns already shaped it), so it is not rewritten a second time."""
    if not person:
        return _run(tenant_id, question, role, person, reading)
    turns = history(tenant_id, person)
    if reading:
        rw = {"question": question, "changed": False, "note": None}
    else:
        rw = rewrite(tenant_id, question, turns) if turns else {"question": question, "changed": False, "note": None}
    result = _run(tenant_id, rw["question"], role, person, reading)
    if rw["changed"]:
        result["understood_as"] = rw["question"]
    if rw["note"]:
        result["conversation_note"] = rw["note"]
    _record(tenant_id, person, question, rw["question"] if rw["changed"] else None, result)
    return result


def _run(tenant_id: str, question: str, role: str, person: Optional[str], reading: Any) -> Dict[str, Any]:
    if reading:     # only then: stand-ins of run() in older tests take no reading
        return layer5_execution.run(tenant_id, None, question, role=role, person=person, reading=reading)
    return layer5_execution.run(tenant_id, None, question, role=role, person=person)


def outcome(turn: Dict[str, Any]) -> str:
    """How an earlier turn ended, in plain words -- its values are not kept (C2 a)."""
    if turn.get("status") == "success":
        n = turn.get("row_count")
        if n is not None:
            return f"{n} row{'' if n == 1 else 's'} (ask again to see {'it' if n == 1 else 'them'})"
        return "Answered (ask again to see the answer)"
    if turn.get("status") == "blocked":
        return "Not answered"
    if turn.get("status") == "ask_back":
        return "Asked which reading you meant"
    return "Something went wrong"
