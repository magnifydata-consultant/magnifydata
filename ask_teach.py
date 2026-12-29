"""
ask_teach.py -- (docs/PROPOSAL_ASK_BACK.md B: people add their own words when Ask does not
understand them; a suggestion an administrator confirms, an administrator's own counts at once).

People TEACH Ask their own words:
  * after Ask asked back and they chose a reading, Ask offers "Remember that 'payers cover' means Payer
    coverage in Encounters?" -- the words of the question part, for the column they chose;
  * on the business glossary page, they add their team's or region's words to a term.
An ADMINISTRATOR's word works at once (a synonym of the term). Anyone else's is a SUGGESTION, kept on the term
(`business_glossary.suggested_synonyms`) until an administrator confirms or rejects it -- one person's habit does not
change everyone's answers unseen. A confirmed word is an ordinary synonym: answering reads it on the next question
and a matched term settles the reading, so Ask does not ask again.

When no signed-off term is linked to the chosen column, the word is kept on a NEW term named after the column, which
stays switched off (and its link unconfirmed) until an administrator confirms the word -- then the term, its link and
the word count, together.

Open edition (Ask and the glossary are open).
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import database
import glossary_edit

MAX_WORDS = 80


class TeachError(ValueError):
    """A word that cannot be taught -- in plain words."""


def _is_admin(actor: Optional[str]) -> bool:
    u = database.fetch_one("SELECT role, active_flag FROM app_user WHERE user_id = :a OR lower(email) = lower(:a)",
                           {"a": actor or ""}) if actor else None
    return bool(u and u["active_flag"] and u["role"] == "admin")


def _word(phrase: Any) -> str:
    words = glossary_edit._clean_synonyms(str(phrase or "").replace(",", " "))
    w = words[0] if words else ""
    if len(w) < 2 or len(w) > MAX_WORDS:
        raise TeachError("Say the words people use -- between 2 and 80 characters.")
    return w


def _suggestions(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw = row.get("suggested_synonyms")
    if isinstance(raw, list):
        return raw
    try:
        return json.loads(raw) if raw else []
    except (TypeError, ValueError):
        return []


def _term_for(tenant_id: str, table_id: str, column_name: Optional[str]) -> Optional[Dict[str, Any]]:
    """The signed-off term confirmed-linked to this column (or, without one, to the table)."""
    return database.fetch_one(
        "SELECT g.* FROM business_glossary g JOIN glossary_term_mapping m ON m.glossary_id = g.glossary_id AND "
        "m.status = 'confirmed' WHERE g.tenant_id = :t AND g.active_flag = TRUE AND m.table_id = :x AND "
        "COALESCE(m.column_name, '') = COALESCE(CAST(:c AS TEXT), '') ORDER BY g.term LIMIT 1",
        {"t": tenant_id, "x": table_id, "c": column_name})


def _new_term(tenant_id: str, table_id: str, column_name: Optional[str], actor: str) -> Dict[str, Any]:
    """A term for a column no term names yet -- switched off, its link unconfirmed, until a word on it is confirmed."""
    import semantic
    t = database.fetch_one("SELECT table_name FROM table_metadata WHERE table_id = :x AND tenant_id = :t",
                           {"x": table_id, "t": tenant_id})
    if not t:
        raise TeachError("That reading is no longer in this workspace's data.")
    s = database.fetch_one("SELECT business_name, business_description FROM semantic_column_metadata WHERE table_id = "
                           ":x AND column_name = :c", {"x": table_id, "c": column_name}) if column_name else None
    name = ((s or {}).get("business_name") or (column_name or t["table_name"]).replace("_", " ")).strip().capitalize()
    existing = glossary_edit.find_term(tenant_id, name)
    if existing:
        return existing
    definition = ((s or {}).get("business_description") or
                  f"{name}, as recorded in {t['table_name'].replace('_', ' ')} -- taught in Ask by the people asking.")
    gid = semantic.add_glossary_term(tenant_id, name, definition, related_table_id=table_id,
                                     related_column_name=column_name, applies_to="column" if column_name else "table")
    database.execute("UPDATE business_glossary SET active_flag = FALSE, is_reviewed = FALSE, term_source = 'human' "
                     "WHERE glossary_id = :g", {"g": gid})
    semantic.propose_glossary_mapping(tenant_id, gid, table_id, column_name, source="human", confidence=1.0,
                                      reason="taught in Ask", actor=actor)
    return database.fetch_one("SELECT * FROM business_glossary WHERE glossary_id = :g", {"g": gid})


def _confirm_term(tenant_id: str, gid: str, actor: str) -> None:
    import semantic
    row = database.fetch_one("SELECT active_flag, is_reviewed FROM business_glossary WHERE glossary_id = :g", {"g": gid})
    if row and not (row["active_flag"] and row["is_reviewed"]):
        semantic.confirm_glossary_term(gid, actor=actor)
    for m in database.fetch_all("SELECT mapping_id FROM glossary_term_mapping WHERE glossary_id = :g AND tenant_id = "
                                ":t AND status = 'pending'", {"g": gid, "t": tenant_id}):
        semantic.confirm_glossary_mapping(m["mapping_id"], tenant_id, actor=actor)


def teach(tenant_id: str, actor: str, phrase: Any, table_id: Optional[str] = None, column_name: Optional[str] = None,
          glossary_id: Optional[str] = None, question: Optional[str] = None) -> Dict[str, Any]:
    """Teach a word for a term (`glossary_id`) or for the column a person chose (`table_id`, `column_name`).
    Returns {"done": "added" | "suggested" | "known", "term": ...}."""
    if not actor:
        raise TeachError("Sign in to teach Ask a word.")
    word = _word(phrase)
    if glossary_id:
        term = database.fetch_one("SELECT * FROM business_glossary WHERE glossary_id = :g AND tenant_id = :t",
                                  {"g": glossary_id, "t": tenant_id})
        if not term:
            raise TeachError("No such term in this workspace.")
    elif table_id:
        term = _term_for(tenant_id, table_id, column_name) or _new_term(tenant_id, table_id, column_name, actor)
    else:
        raise TeachError("Say which term the words are for.")
    if word == term["term"].lower() or word in glossary_edit._clean_synonyms(term.get("synonyms")):
        return {"done": "known", "term": term["term"]}
    if _is_admin(actor):
        _confirm_term(tenant_id, term["glossary_id"], actor)
        glossary_edit.edit_term(tenant_id, term["glossary_id"], actor, add_synonyms=word)
        return {"done": "added", "term": term["term"]}
    sug = [s for s in _suggestions(term) if s.get("word") != word]
    sug.append({"word": word, "by": actor, "at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "question": (question or "")[:300] or None})
    database.execute("UPDATE business_glossary SET suggested_synonyms = :s WHERE glossary_id = :g",
                     {"s": json.dumps(sug), "g": term["glossary_id"]})
    glossary_edit._journal(tenant_id, actor, f"'{word}' suggested as a word for the glossary term '{term['term']}' -- "
                           f"an administrator confirms it.", {"glossary_id": term["glossary_id"], "word": word},
                           f"suggest:{uuid.uuid4().hex[:8]}")
    return {"done": "suggested", "term": term["term"]}


def pending(tenant_id: str) -> List[Dict[str, Any]]:
    """Every suggested word waiting for an administrator, with its term and where the term points."""
    out = []
    for r in database.fetch_all(
            "SELECT g.glossary_id, g.term, g.active_flag, g.suggested_synonyms, (SELECT string_agg(t.table_name || "
            "coalesce('.' || m.column_name, ''), ', ') FROM glossary_term_mapping m JOIN table_metadata t USING "
            "(table_id) WHERE m.glossary_id = g.glossary_id AND m.status IN ('confirmed', 'pending')) AS links FROM "
            "business_glossary g WHERE g.tenant_id = :t AND g.suggested_synonyms IS NOT NULL ORDER BY g.term",
            {"t": tenant_id}):
        for s in _suggestions(r):
            out.append({"glossary_id": r["glossary_id"], "term": r["term"], "new_term": not r["active_flag"],
                        "links": r["links"], **s})
    return out


def decide(tenant_id: str, actor: str, glossary_id: str, word: str, confirm: bool) -> Dict[str, Any]:
    """ADMIN ONLY: confirm a suggested word (it becomes a synonym; a new term and its link with it) or reject it."""
    if not _is_admin(actor):
        raise PermissionError("Only an administrator can confirm or reject a suggested word.")
    term = database.fetch_one("SELECT * FROM business_glossary WHERE glossary_id = :g AND tenant_id = :t",
                              {"g": glossary_id, "t": tenant_id})
    if not term or not any(s.get("word") == word for s in _suggestions(term)):
        raise TeachError("That word is no longer waiting -- someone may have decided it already.")
    rest = [s for s in _suggestions(term) if s.get("word") != word]
    database.execute("UPDATE business_glossary SET suggested_synonyms = :s WHERE glossary_id = :g",
                     {"s": json.dumps(rest) if rest else None, "g": glossary_id})
    if confirm:
        _confirm_term(tenant_id, glossary_id, actor)
        glossary_edit.edit_term(tenant_id, glossary_id, actor, add_synonyms=word)
        return {"done": "confirmed", "term": term["term"], "word": word}
    if not rest and not term["active_flag"] and not term["is_reviewed"]:
        # a term made only to hold this suggestion, never confirmed: it goes with it (its link too)
        database.execute("DELETE FROM business_glossary WHERE glossary_id = :g AND tenant_id = :t",
                         {"g": glossary_id, "t": tenant_id})
    glossary_edit._journal(tenant_id, actor, f"The suggested word '{word}' for '{term['term']}' was rejected.",
                           {"glossary_id": glossary_id, "word": word}, f"reject:{uuid.uuid4().hex[:8]}")
    return {"done": "rejected", "term": term["term"], "word": word}
