"""
layer3_retrieval.py -- Governed Context Layer 3 (Retrieval + ranking),
Phase 12 /.

First real code for Layer 3 -- everything before this was compilation
(Layer 1) and embedding (Layer 2). This module takes a
natural-language question and returns SCORED CANDIDATES (tables,
columns, metrics) for Layer 4 (Assembly, not built yet) to turn into a
prompt. It does NOT generate SQL and does NOT call a customer's own key
both the question-embedding call and the slot
decomposition call below are retrieval-time helper calls, not the final
NL2SQL generation Phase 15 will do, so both use the Implementation
(platform-owned) embedding_provider_config, same as Layer 1/2
explicitly-deferred interim answer, changeable later without touching
anything downstream of retrieve()'s return value.

Governance is a HARD PRE-FILTER, never a post-filter -- every
candidate query below filters `ai_eligible = TRUE` in the WHERE clause
itself; an ineligible row is never scored, let alone returned as "found
but blocked."

Three retrievable units, in precedence order -- Metrics > Tables >
Columns. A high-confidence metric match bypasses table/column
assembly entirely; a moderate match still surfaces as extra context but
falls through to normal table/column retrieval.

Four scoring channels for table/column candidates:
1. Semantic relevance -- pgvector cosine distance (`<=>`) against
   `searchable_text` embeddings.
2. Exact/glossary-term match -- a SEPARATE, stronger channel, not folded
   into vector similarity. A literal `business_glossary.term` hit in the
   question/slot text is a near-deterministic signal.
3. Structural/join confidence (multi-table only) -- reuses
   `table_relationship_metadata` directly. REAL CORRECTION vs
   "status" language: the actual schema has no `status` column at all --
   confirmed by reading it plus relationships.py's confirm_relationship()/
   reject_relationship(). CONFIRMED = is_reviewed=TRUE AND
   active_flag=TRUE; SUGGESTED = is_reviewed=FALSE AND active_flag=TRUE;
   REJECTED = active_flag=FALSE, excluded by the WHERE clause itself so
   a rejected relationship can never be surfaced, "never used, full
   stop" exactly as intended, just via two booleans instead of a
   tri-state column.
4. Trust -- `governed_context_table.trust_score` / `metric_metadata.
   trust_score`, computed at compile time, just READ here.
   Columns have no trust_score of their own -- they inherit their
   parent table's.

Multi-table questions decompose into semantic slots (measure/dimension/
entity/filter) via one LLM call; single-table questions hard
pre-select top-1; multi-table questions expose real scored candidates
per slot (not a silently pre-decided join) plus the join-path confidence
between each slot's leading candidate, for Layer 4 to reason about.

Ranking weights (SEMANTIC_WEIGHT/EXACT_MATCH_BOOST/TABLE_GLOSSARY_TIEBREAK/TRUST_WEIGHT) are
hardcoded module constants for this v1, not yet tenant-configurable --
flagged explicitly, same "not yet decided" posture used for several
of its own open items, not silently presented as the only valid tuning.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import time
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

import credential_security
import chat_llm
import database
import editions
import governance
import synonym_quality

logger = logging.getLogger("byod.layer3_retrieval")

# CHAT_MODEL/CHAT_PRICE_IN_PER_1M/CHAT_PRICE_OUT_PER_1M
# removed -- decompose_question() now resolves its model/pricing via
# chat_llm.call_chat(tenant_id, ...) same as four scripts and
# update_ai_layer.py migration. EMBED_PRICE_PER_1M stays
# embeddings are a genuinely different API surface chat_llm.py doesn't
# cover, unchanged here.
EMBED_PRICE_PER_1M = {"text-embedding-3-small": 0.02, "text-embedding-3-large": 0.13}

# Retrieval-time ranking weights -- v1, hardcoded, NOT tenant-configurable yet (unlike
# trust_score_config, which IS tenant-configurable but governs compile-time trust_score,
# a different value used as an INPUT to TRUST_WEIGHT below, not this weight itself).
SEMANTIC_WEIGHT = 0.5
EXACT_MATCH_BOOST = 0.3   # additive, on top of the weighted composite, when a glossary term literally matches
ASK_BACK_MARGIN = 0.03    # two plans reading different tables this close -> ask which is meant
TERM_PLAN_BOOST = 0.05   # a part's signed-off term's table fits this much better than the part's best
# (first part): when the SQL path chooses its ONE table, a literal glossary hit is a TIE-BREAKER,
# not an override. 0.05 = a 0.1 difference in similarity (SEMANTIC_WEIGHT 0.5): the business's word decides between
# tables that are about equally relevant, and no longer outranks a clearly better match. Since the glossary's
# meaning is inside each table's embedding already, so the full EXACT_MATCH_BOOST counted it twice -- build 4's
# facts_first run had 75 of 88 wrong SQL answers on a table that was not the question's subject. Columns keep
# EXACT_MATCH_BOOST (score_columns, unchanged).
TABLE_GLOSSARY_TIEBREAK = 0.05
TRUST_WEIGHT = 0.2

# Metric bypass thresholds, in cosine SIMILARITY (1 - distance), v1 hardcoded.
METRIC_BYPASS_SIMILARITY = 0.85   # high-confidence: skip table/column assembly entirely
METRIC_MODERATE_SIMILARITY = 0.60  # below bypass but above this: surface as extra context only

# Fact bypass -- same 0.85/0.60 mechanics as metrics
# above (own stated design: facts are "a fourth thing in the
# same retrieval pool," not a separately-tuned mechanism), kept as their
# own named constants rather than literally reusing METRIC_* -- same
# per-domain-constant convention this file already uses (METRIC_* isn't
# shared with a generic THRESHOLD name either), so facts and metrics can
# be tuned independently later if real usage ever calls for it.
FACT_BYPASS_SIMILARITY = 0.85
FACT_MODERATE_SIMILARITY = 0.60

# real gap found on the first live single_table run
# no floor existed at all; the top-scoring table was always returned as
# THE answer regardless of how weak its actual similarity was. Threshold
# set BELOW the real customer-table match (0.4056, a legitimate correct
# match against a long, tag-dense compiled_summary) so genuine-but-modest
# matches still pass; only clearly unrelated questions should fall below
# it. v1, hardcoded, same "not yet decided" posture as the other
# thresholds -- tune once more real questions have been run.
NO_MATCH_SIMILARITY = 0.25

TOP_K_CANDIDATES = 5  # candidates returned per slot, per unit type


# ---------------------------------------------------------------------------
# Implementation-config bootstrap -- same credential as Layer 2,
# deliberately NOT the future SQL Agent BYOK config.
# ---------------------------------------------------------------------------
def get_implementation_config(tenant_id: str) -> Optional[Dict[str, Any]]:
    """Returns the tenant's active embedding_provider_config row, or None
    -- library-style (no sys.exit like run_embeddings.py's CLI-only
    get_active_provider_config()), since retrieve() is meant to be
    called from a future SQL Agent request path, not a script."""
    row = database.fetch_one(
        "SELECT * FROM embedding_provider_config WHERE tenant_id = :tid AND active_flag = TRUE ORDER BY created_at LIMIT 1",
        {"tid": tenant_id},
    )
    if not row or row["provider"] not in ("openai", "ollama"):
        return None  # Gemini not implemented here either, same scope limit
    return row


def _embed_text(text: str, api_key: str, model: str, dimensions: int, provider: str = "openai") -> tuple:
    """Single-text embed -- same endpoint/shape as run_embeddings.embed_batch(),
    just input=[text] with one element, since a question/slot is one string,
    not a batch of rows to embed."""
    if provider == "ollama":            # the same local model that built the index
        import run_embeddings
        vectors, tokens = run_embeddings.ollama_embed([text], model, dimensions)
        return vectors[0], tokens
    body = {"input": [text], "model": model, "dimensions": dimensions}
    req = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["embedding"], data["usage"]["total_tokens"]


def _embed(config: Dict[str, Any], text: str, api_key: str, model: str, dimensions: int) -> tuple:
    """the question embedded by the same model as the index -- the OpenAI call keeps its exact
    shape (callers and tests rely on it); only a local model passes its provider."""
    if config.get("provider") == "ollama":
        return _embed_text(text, api_key, model, dimensions, provider="ollama")
    return _embed_text(text, api_key, model, dimensions)


def _vec_literal(vector: List[float]) -> str:
    """Same pgvector text-literal shape run_embeddings.write_embeddings()
    uses, CAST(:vec AS vector) not :vector -- real,
    already-hit SQLAlchemy bind-parameter bug, applied here preemptively."""
    return "[" + ",".join(str(v) for v in vector) + "]"


# ---------------------------------------------------------------------------
# Slot decomposition
# ---------------------------------------------------------------------------
_SLOT_SYSTEM_PROMPT = (
    "You decompose a business question about a company's data into retrieval slots. "
    "Respond with ONLY a JSON object, no prose, no markdown fence: "
    '{"is_multi_table": true|false, "slots": [{"slot_type": "measure|dimension|entity|filter", "text": "..."}]}. '
    "is_multi_table is true only if answering genuinely requires combining more than one "
    "table's worth of concepts (e.g. a measure from one table broken down by a dimension "
    "that plausibly lives in a different table). For a simple single-table question, return "
    "is_multi_table=false and exactly one slot with slot_type=\"entity\" and text equal to the "
    "whole question."
)


def _parse_slot_response(raw_text: str, question: str) -> Dict[str, Any]:
    """Defensive JSON parse, same posture as update_ai_layer._parse_tag_list()
    strips a markdown fence if the model added one despite being
    told not to. Falls back to a safe single-table default on ANY parse
    failure, never raises -- a slot-decomposition failure should degrade
    to "treat as single-table," not break retrieval entirely."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        slots = parsed.get("slots") or []
        if not slots:
            raise ValueError("empty slots")
        clean_slots = []
        for s in slots:
            slot_type = s.get("slot_type") if isinstance(s, dict) else None
            text = s.get("text") if isinstance(s, dict) else None
            if slot_type in ("measure", "dimension", "entity", "filter") and text:
                clean_slots.append({"slot_type": slot_type, "text": str(text)})
        if not clean_slots:
            raise ValueError("no valid slots")
        return {"is_multi_table": bool(parsed.get("is_multi_table")), "slots": clean_slots}
    except (json.JSONDecodeError, ValueError, AttributeError, TypeError):
        logger.warning("layer3_retrieval: slot decomposition parse failed, falling back to single-table. raw=%r", raw_text)
        return {"is_multi_table": False, "slots": [{"slot_type": "entity", "text": question}]}


def decompose_question(question: str, tenant_id: str) -> Dict[str, Any]:
    """used to silently discard result["tokens"]/["cost"]
    entirely -- the second half of the missing-cost-tracking bug, on top of
    _call_chat() not computing a cost in the first place. Now carried
    through in the returned dict alongside is_multi_table/slots.

    now calls chat_llm.call_chat(tenant_id, ...)
    directly -- own _call_chat() removed, same consolidation
    already did for the four suggestion/description scripts and did
    for update_ai_layer.py. This is a LIVE, per-question call (unlike
    those batch scripts) -- migrated with the same care, verified with
    the network call mocked before shipping, not assumed safe by
    analogy. temperature=0.1 preserved (classification, not generation,
    deliberately lower than the 0.3 generation-phase scripts use)."""
    result = chat_llm.call_chat(tenant_id, _SLOT_SYSTEM_PROMPT, question, max_tokens=300, temperature=0.1)
    parsed = _parse_slot_response(result["text"], question)
    parsed["tokens"] = result["tokens"]
    parsed["cost"] = result["cost"]
    return parsed


# ---------------------------------------------------------------------------
# Glossary exact-match channel
# ---------------------------------------------------------------------------
def fetch_glossary_terms(tenant_id: str, connection_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Active glossary terms mapped to a table/column in the given
    connection, OR (connection_id now optional)
    every ACTIVE connection under the tenant when omitted -- plus their
    synonyms -- fetched once per retrieve() call, matched in Python
    against slot text (a handful of terms, cheap substring check; no
    need for a second embedding call just for exact matching)."""
    return database.fetch_all(
        """
        SELECT g.term, g.synonyms, g.definition, m.table_id,
               -- DECISIONS.md #688: a term linked to the table's KEY (a count of its rows: "Patients") names the
               -- TABLE -- linked to patients.id it sent every "female patients" to the id column
               CASE WHEN k.is_primary_key IS TRUE THEN NULL ELSE m.column_name END AS column_name
        FROM business_glossary g
        JOIN glossary_term_mapping m ON m.glossary_id = g.glossary_id
        JOIN table_metadata t ON t.table_id = m.table_id
        JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
        LEFT JOIN column_metadata k ON k.table_id = m.table_id AND k.column_name = m.column_name
        WHERE g.tenant_id = :tid AND g.active_flag = TRUE AND (:cid IS NULL OR t.connection_id = :cid)
          AND m.status = 'confirmed'  -- DECISIONS.md #197: pending/rejected links never steer retrieval
        """,
        {"tid": tenant_id, "cid": connection_id},
    )


def _word_in(word: str, text_l: str) -> bool:
    """a WHOLE word or phrase (its plural too: 'payers', 'males') -- never inside another word
    ('pay' in 'payer', 'plan' in 'explanation')."""
    return re.search(r"(?<!\w)" + re.escape(word.lower()) + r"(?:s|es)?(?!\w)", text_l) is not None


def match_glossary_terms(text: str, terms: List[Dict[str, Any]], broad: Optional[set] = None) -> List[Dict[str, Any]]:
    """Literal, case-insensitive match of a term or one of its synonyms -- a real hit is a near-deterministic signal
    so this is deliberately simple and NOT fuzzy; a fuzzy match belongs in the semantic channel, not here.
    whole words only, and a BROAD one-word synonym (`broad` = {(term lower, word lower)}) is
    not the business's exact word -- on Synthea "pay" matched every "payer" and "cost" every "medication cost"."""
    text_l = (text or "").lower()
    matches = []
    for t in terms:
        key = (t.get("term") or "").strip().lower()
        candidates = [t["term"]] + [s.strip() for s in (t.get("synonyms") or "").split(",") if s.strip()]
        if any(_word_in(c, text_l) for c in candidates
               if c and (key, c.strip().lower()) not in (broad or ())):
            matches.append(t)
    return matches


def expand_with_glossary(question: str, glossary_terms: List[Dict[str, Any]]) -> tuple:
    """the pre-built glossary used to steer only the
    SQL fallback's table/column scoring. Facts and metrics -- the trusted,
    checked layer that is supposed to be tried FIRST -- were matched on the
    raw question's embedding alone, so a person who typed a synonym
    ("salary") got no help from the glossary that exists precisely to
    translate it ("Employee Pay Rate").

    Returns (expanded_question, canonical_names_added). A canonical term
    already present in the question isn't added again; no glossary hit
    returns the question unchanged with an empty list."""
    q_l = question.lower()
    names, seen = [], set()
    for t in match_glossary_terms(question, glossary_terms):
        name = t["term"]
        if name.lower() in q_l or name.lower() in seen:
            continue
        seen.add(name.lower())
        names.append(name)
    if not names:
        return question, []
    return f"{question} ({', '.join(names)})", names


def vocabulary_for_question(question: str, glossary_terms: List[Dict[str, Any]], limit: int = 8,
                            broad: Optional[set] = None) -> List[Dict[str, Any]]:
    """the business's signed-off words that appear in the question, for the step that
    DECIDES whether a fact answers it (adjudicate_fact_answer). Until the glossary only steered the
    search (expand_with_glossary); the checked answer never saw it, so a confirmed synonym whose everyday
    meaning differs from its term (a word for pay vs an average rate) reached the right metric and was then
    judged \"not answerable\" on general knowledge.

    Stricter than the search's substring match: a word counts only as a WHOLE word or phrase in the question,
    because what this feeds is a judgement, not a recall hint. One entry per term (a term linked to several
    columns comes back once): {"term", "words", "definition"}. Order = first appearance; at most `limit`.

    `broad` = {(term lower, word lower)} from synonym_quality -- a broad word found in the
    question goes to "possible" (shown to the check as a POSSIBLE meaning) instead of "words" (a confirmed one); the
    key is present only when there is such a word, so everything else returns exactly as before."""
    q_l = (question or "").lower()
    out: Dict[str, Dict[str, Any]] = {}
    for t in glossary_terms:
        name = (t.get("term") or "").strip()
        if not name:
            continue
        words = [name] + [s.strip() for s in (t.get("synonyms") or "").split(",") if s.strip()]
        hits = []
        for w in words:
            m = re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", q_l)
            if m and w.lower() not in [h[1].lower() for h in hits]:
                hits.append((m.start(), w))
        if not hits:
            continue
        cur = out.setdefault(name.lower(), {"term": name, "words": [], "definition": (t.get("definition") or "").strip(),
                                           "tables": [], "_pos": min(h[0] for h in hits)})
        if t.get("table_id") and t["table_id"] not in cur["tables"]:
            cur["tables"].append(t["table_id"])
        for _, w in sorted(hits):
            if w.lower() not in [x.lower() for x in cur["words"]]:
                cur["words"].append(w)
    ordered = sorted(out.values(), key=lambda v: v["_pos"])[:limit]
    result = []
    for v in ordered:
        item = {k: v[k] for k in ("term", "words", "definition", "tables")}
        flagged = [w for w in v["words"] if (v["term"].lower(), w.lower()) in (broad or ())]
        if flagged:  # a broad word inside a confirmed phrase of the same term adds nothing
            item["words"] = [w for w in v["words"] if w not in flagged]
            possible = [w for w in flagged
                        if not any(re.search(r"(?<!\w)" + re.escape(w.lower()) + r"(?!\w)", c.lower()) for c in item["words"])]
            if possible:
                item["possible"] = possible
        result.append(item)
    return result


def candidate_tables(candidates: List[Dict[str, Any]]) -> set:
    """the tables the checked answer's candidates are BUILT ON -- a fact's source tables
    (intelligence_fact_source), a metric's base table. Ids of the form \"metric:<metric_id>\" are metrics."""
    fact_ids = [c["fact_id"] for c in candidates if c.get("fact_id") and not str(c["fact_id"]).startswith("metric:")]
    metric_ids = [str(c["fact_id"])[len("metric:"):] for c in candidates if str(c.get("fact_id") or "").startswith("metric:")]
    tables = set()
    if fact_ids:
        tables |= {r["table_id"] for r in database.fetch_all(
            "SELECT DISTINCT table_id FROM intelligence_fact_source WHERE fact_id = ANY(:ids)", {"ids": fact_ids})}
    if metric_ids:
        tables |= {r["base_table_id"] for r in database.fetch_all(
            "SELECT base_table_id FROM metric_metadata WHERE metric_id = ANY(:ids) AND base_table_id IS NOT NULL",
            {"ids": metric_ids})}
    return tables


# words about WHERE a description's data came from (a copy, a sample) -- generic English, nothing
# about any particular data. Such remarks say nothing about what a fact is about and made the check doubt (trial 1).
_PROVENANCE = r"(?:sample|samples|static|snapshot|benchmark|extract|copy|demo|demonstration|live|operational|periodic)"
_PROVENANCE_PHRASE = re.compile(r"\s+(?:in|from|of|within)\s+(?:the|a|an|this|that|these|our)\s+[^,;.]*?\b"
                                + _PROVENANCE + r"\b(?:[^.;]*?\b(?:database|dataset|source|copy|extract|snapshot|sample)\b)?",
                                re.I)
_PROVENANCE_LEAD = re.compile(r"^(?:a|an|the|this)\s+[^,;.]*?\b" + _PROVENANCE + r"\b[^,;.]*?\s+of\s+", re.I)


def _subject_sentence(description: Optional[str]) -> str:
    """The first sentence of a table description, without remarks about where the data came from: a leading
    "A static sample table of ...", an "... in the sample database" phrase, a trailing "; it is not a live source"."""
    first = re.split(r"(?<=[.!?])\s+", (description or "").strip(), maxsplit=1)[0].rstrip(".")
    has = lambda p: re.search(r"\b" + _PROVENANCE + r"\b", p, re.I)  # noqa: E731
    segments = [g for g in re.split(r"\s*;\s*|\s+[-\u2013\u2014]+\s+", first) if g]
    segments = segments[:1] + [g for g in segments[1:] if not has(g)]  # a trailing remark about provenance goes
    main = _PROVENANCE_PHRASE.sub("", _PROVENANCE_LEAD.sub("", segments[0])) if segments else ""
    parts = [p for g in [main] + segments[1:] for p in re.split(r"\s*,\s*", g) if p.strip() and not has(p)]
    out = ", ".join(parts).strip()
    return (out[:1].upper() + out[1:240] + ".") if out else ""


def candidate_subjects(candidates: List[Dict[str, Any]]) -> Dict[str, str]:
    """what each checked-answer candidate is ABOUT -- its source table's business name and
    the first sentence of its business description (the reviewed one, else the AI one); a fact built on several
    tables lists each. Until the check saw only the fact's own text, so a true fact about another subject (a
    supplier's price for "the price of our items") could be accepted. fact_id -> "Name: First sentence." Ids
    without a known table are left out (the check then sees the fact exactly as before)."""
    fact_ids = [c["fact_id"] for c in candidates if c.get("fact_id") and not str(c["fact_id"]).startswith("metric:")]
    metric_ids = [str(c["fact_id"])[len("metric:"):] for c in candidates if str(c.get("fact_id") or "").startswith("metric:")]
    tables_of: Dict[str, List[str]] = {}
    if fact_ids:
        for r in database.fetch_all("SELECT DISTINCT fact_id, table_id FROM intelligence_fact_source "
                                    "WHERE fact_id = ANY(:ids) ORDER BY fact_id, table_id", {"ids": fact_ids}):
            tables_of.setdefault(r["fact_id"], []).append(r["table_id"])
    if metric_ids:
        for r in database.fetch_all("SELECT metric_id, base_table_id FROM metric_metadata WHERE metric_id = ANY(:ids) "
                                    "AND base_table_id IS NOT NULL", {"ids": metric_ids}):
            tables_of.setdefault("metric:" + r["metric_id"], []).append(r["base_table_id"])
    all_tables = sorted({t for ts in tables_of.values() for t in ts})
    about: Dict[str, str] = {}
    if all_tables:
        for r in database.fetch_all(
                "SELECT t.table_id, t.table_name, s.business_name, "
                "COALESCE(NULLIF(s.business_description, ''), s.ai_business_description) AS description "
                "FROM table_metadata t LEFT JOIN semantic_table_metadata s ON s.table_id = t.table_id "
                "WHERE t.table_id = ANY(:ids)", {"ids": all_tables}):
            name = (r["business_name"] or r["table_name"] or "").strip()
            first = _subject_sentence(r["description"])
            about[r["table_id"]] = f"{name}: {first}" if first else name
    out = {}
    for fid, ts in tables_of.items():
        parts = [about[t] for t in ts if about.get(t)]
        if parts:
            out[fid] = "; ".join(parts)
    return out


def vocabulary_for_candidates(vocabulary: Optional[List[Dict[str, Any]]], candidates: List[Dict[str, Any]]) -> tuple:
    """of the signed-off terms found in the question, only those a candidate is built on
    (the term is linked to a table the candidate comes from) are given to the checked answer. A word alone
    must not tie a question to an unrelated fact -- on the user's glossary a generic synonym such as a
    \"category\" word belongs to a product term, and \"Category of Employees\" must not be steered to products.
    Returns (given, left_out) as term lists of the same shape."""
    if not vocabulary:
        return [], []
    tables = candidate_tables(candidates)
    given = [v for v in vocabulary if set(v.get("tables") or []) & tables]
    left_out = [v for v in vocabulary if v not in given]
    return given, left_out


def merge_fact_candidates(a: List[Dict[str, Any]], b: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    """union of two retrieval passes, each fact keeping
    its BEST similarity across them. The raw-question pass is one of the
    inputs, so a fact that matched before can never score lower or vanish
    because a second pass also ran -- expansion can only add recall."""
    best: Dict[str, Dict[str, Any]] = {}
    for c in list(a) + list(b):
        cur = best.get(c["fact_id"])
        if cur is None or c["similarity"] > cur["similarity"]:
            best[c["fact_id"]] = c
    return sorted(best.values(), key=lambda c: -c["similarity"])[:k]


def better_match_result(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Of two {"bypass","moderate"} results (metric or fact), the one whose
    best candidate is more similar. Ties keep `a` (the raw-question pass)."""
    def sim(r):
        m = r.get("bypass") or r.get("moderate")
        return m["similarity"] if m else -1.0
    return b if sim(b) > sim(a) else a


def build_glossary_context(glossary_matches: List[Dict[str, Any]], table_names: Dict[str, str],
                           max_terms: int = 6, max_links: int = 4) -> List[Dict[str, Any]]:
    """the matched glossary terms, as trusted context for
    the SQL fallback's prompt -- term, its pre-built definition, and the
    real table.column(s) it is CONFIRMED to map to. Deduplicated by term,
    bounded so a broad question can't flood the prompt."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for m in glossary_matches:
        g = grouped.setdefault(m["term"], {"term": m["term"], "definition": m.get("definition"), "linked": [],
                                           "synonyms": m.get("synonyms") or ""})  # for the use test
        tname = table_names.get(m.get("table_id"))
        if tname and m.get("column_name"):
            ref = f"{tname}.{m['column_name']}"
            if ref not in g["linked"] and len(g["linked"]) < max_links:
                g["linked"].append(ref)
    return [g for g in grouped.values() if g["definition"] or g["linked"]][:max_terms]


# ---------------------------------------------------------------------------
# Table / column semantic + trust scoring (governance pre-filter inline)
# ---------------------------------------------------------------------------
def _reporting_filter(tenant_id: str) -> str:
    """which tables Ask may be offered when the workspace has a Reporting layer -- with the switch
    on, the Reporting tables and not the source tables they cover; off, the sources only. '' without the feature."""
    pass  # (full-version code removed in the open edition)
    return ""


def score_tables(tenant_id: str, connection_id: Optional[str], slot_vector: List[float],
                  glossary_matches: List[Dict[str, Any]], limit: int = TOP_K_CANDIDATES) -> List[Dict[str, Any]]:
    rows = database.fetch_all(
        f"""
        SELECT gc.table_id, gc.compiled_summary, gc.trust_score,
               gc.embedding_vector <=> CAST(:qvec AS vector) AS distance
        FROM governed_context_table gc
        JOIN table_metadata t ON t.table_id = gc.table_id
        JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
        WHERE gc.tenant_id = :tid AND (:cid IS NULL OR t.connection_id = :cid)
          AND gc.ai_eligible = TRUE
          AND gc.embedding_vector IS NOT NULL
          {_reporting_filter(tenant_id)}
        ORDER BY distance ASC
        LIMIT :lim
        """,
        {"tid": tenant_id, "cid": connection_id, "qvec": _vec_literal(slot_vector), "lim": limit * 3},
        # over-fetch 3x before glossary boosting/re-sort, so a glossary-matched
        # table that wasn't in the raw top-K by vector distance alone can still surface
    )
    # every glossary hit marks its table, a column-level one too (noted the old "is None or True" -- the
    # condition was dead; this states what it did)
    glossary_table_ids = {g["table_id"] for g in glossary_matches}
    scored = []
    for r in rows:
        similarity = max(0.0, min(1.0, 1.0 - float(r["distance"])))
        trust = float(r["trust_score"]) if r["trust_score"] is not None else 0.5
        exact = r["table_id"] in glossary_table_ids
        # a tie-breaker for the table, not EXACT_MATCH_BOOST
        composite = SEMANTIC_WEIGHT * similarity + TRUST_WEIGHT * trust + (TABLE_GLOSSARY_TIEBREAK if exact else 0.0)
        scored.append({
            "unit": "table", "table_id": r["table_id"], "compiled_summary": r["compiled_summary"],
            "similarity": round(similarity, 4), "trust_score": round(trust, 4),
            "exact_glossary_match": exact, "score": round(composite, 4),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:limit]


def score_columns(tenant_id: str, connection_id: Optional[str], slot_vector: List[float],
                   glossary_matches: List[Dict[str, Any]], table_ids: Optional[List[str]] = None,
                   limit: int = TOP_K_CANDIDATES) -> List[Dict[str, Any]]:
    """table_ids, if given, scopes candidates to those tables (e.g. the
    single-table hard-pre-select case, once the table is chosen) --
    left None for the general multi-table candidate pass. connection_id,
    if given, scopes to one connection; left None
    to search every ACTIVE connection under the tenant."""
    table_filter = "AND gc.table_id = ANY(:table_ids)" if table_ids else ""
    params = {"tid": tenant_id, "cid": connection_id, "qvec": _vec_literal(slot_vector), "lim": limit * 3}
    if table_ids:
        params["table_ids"] = table_ids
    rows = database.fetch_all(
        f"""
        SELECT gc.table_id, gc.column_name, gc.searchable_text, gct.trust_score,
               gc.embedding_vector <=> CAST(:qvec AS vector) AS distance
        FROM governed_context_column gc
        JOIN table_metadata t ON t.table_id = gc.table_id
        JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
        LEFT JOIN governed_context_table gct ON gct.table_id = gc.table_id
        WHERE gc.tenant_id = :tid AND (:cid IS NULL OR t.connection_id = :cid)
          AND gc.ai_eligible = TRUE
          AND gc.embedding_vector IS NOT NULL
          {table_filter}
          {_reporting_filter(tenant_id)}
        ORDER BY distance ASC
        LIMIT :lim
        """,
        params,
    )
    glossary_col_keys = {(g["table_id"], g["column_name"]) for g in glossary_matches if g.get("column_name")}
    glossary_table_ids = {g["table_id"] for g in glossary_matches if g.get("column_name") is None}
    scored = []
    for r in rows:
        similarity = max(0.0, min(1.0, 1.0 - float(r["distance"])))
        trust = float(r["trust_score"]) if r["trust_score"] is not None else 0.5
        exact = (r["table_id"], r["column_name"]) in glossary_col_keys or r["table_id"] in glossary_table_ids
        composite = SEMANTIC_WEIGHT * similarity + TRUST_WEIGHT * trust + (EXACT_MATCH_BOOST if exact else 0.0)
        scored.append({
            "unit": "column", "table_id": r["table_id"], "column_name": r["column_name"],
            "searchable_text": r["searchable_text"], "similarity": round(similarity, 4),
            "trust_score": round(trust, 4), "exact_glossary_match": exact, "score": round(composite, 4),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:limit]


# ---------------------------------------------------------------------------
# (M2): the tables for the WHOLE question, chosen from column evidence
# ---------------------------------------------------------------------------
def best_column_by_table(tenant_id: str, connection_id: Optional[str], slot_vector: List[float],
                         table_ids: List[str]) -> Dict[str, float]:
    """J1: for each candidate table, how well its BEST column Ask may use matches this part of the question."""
    if not table_ids:
        return {}
    rows = database.fetch_all(
        f"""
        SELECT DISTINCT ON (gc.table_id) gc.table_id, gc.embedding_vector <=> CAST(:qvec AS vector) AS distance
        FROM governed_context_column gc
        JOIN table_metadata t ON t.table_id = gc.table_id
        JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
        WHERE gc.tenant_id = :tid AND (:cid IS NULL OR t.connection_id = :cid)
          AND gc.ai_eligible = TRUE AND gc.embedding_vector IS NOT NULL
          AND gc.table_id = ANY(:ids)
          {_reporting_filter(tenant_id)}
        ORDER BY gc.table_id, distance ASC
        """,
        {"tid": tenant_id, "cid": connection_id, "qvec": _vec_literal(slot_vector), "ids": list(table_ids)})
    return {r["table_id"]: round(max(0.0, min(1.0, 1.0 - float(r["distance"]))), 4) for r in rows}


def _table_entries(tenant_id: str, table_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """A table chosen through its columns, shaped like score_tables' entries."""
    if not table_ids:
        return {}
    return {r["table_id"]: {"unit": "table", "table_id": r["table_id"], "compiled_summary": r["compiled_summary"],
                            "trust_score": float(r["trust_score"]) if r["trust_score"] is not None else 0.5,
                            "similarity": 0.0, "score": 0.0, "exact_glossary_match": False}
            for r in database.fetch_all(
                "SELECT table_id, compiled_summary, trust_score FROM governed_context_table WHERE tenant_id = :t "
                "AND table_id = ANY(:i)", {"t": tenant_id, "i": list(table_ids)})}


# a reading needs a column that really fits its part. Measured on Synthea: the readings meant
# (s09: payer coverage 0.648, covered encounters 0.492) against the noise the Reporting layer gave (Npi 0.13, a
# satisfaction score's Race / Gender 0.26, an allergy's encounter 0.43)
ASK_BACK_MIN_COLUMN = 0.45

_READING: "contextvars.ContextVar[Optional[Dict[str, List[str]]]]" = contextvars.ContextVar("ask_reading", default=None)


@contextlib.contextmanager
def reading(chosen: Optional[Dict[str, List[str]]]):
    """the reading a person chose after Ask asked back -- {"prefer": [table ids], "avoid": [...]}
    -- applies to the questions answered inside this block."""
    token = _READING.set(chosen or None)
    try:
        yield
    finally:
        _READING.reset(token)


def _business_names(tenant_id: str, table_ids: List[str]) -> Dict[str, str]:
    return {r["table_id"]: (r["business_name"] or r["table_name"].replace("_", " ")) for r in database.fetch_all(
        "SELECT t.table_id, t.table_name, s.business_name FROM table_metadata t LEFT JOIN semantic_table_metadata s ON "
        "s.table_id = t.table_id WHERE t.tenant_id = :t AND t.table_id = ANY(:i)", {"t": tenant_id, "i": list(table_ids)})}


def _column_words(tenant_id: str, table_id: str, column_name: str) -> str:
    r = database.fetch_one("SELECT business_name FROM semantic_column_metadata WHERE table_id = :t AND column_name = :c",
                           {"t": table_id, "c": column_name})
    return (r and r.get("business_name")) or column_name.replace("_", " ")


def _term_settles(slot: Dict[str, Any], a: str, b: str) -> bool:
    """A signed-off term in the part points to ONE of the two readings' tables -- and the part's terms name no other
    table. Words for two tables ("payers" and "encounters" in s09 on Synthea) settle nothing, also when one of them
    names a source table whose Reporting copy is the other reading (Payers against wide_encounter)."""
    terms = set(slot.get("term_tables") or [])
    return len(terms) == 1 and len(terms & {a, b}) == 1


def ask_back(tenant_id: str, connection_id: Optional[str], slot_results: List[Dict[str, Any]],
             vectors: Dict[str, List[float]], glossary_matches: List[Dict[str, Any]], p: Dict[str, Any]
             ) -> Optional[Dict[str, Any]]:
    """when the best plan's runner-up reads different tables, scores within ASK_BACK_MARGIN, and no signed-off
    term in the parts where they differ settles it -> the two readings in business words (else None)."""
    ru = p.get("runner_up")
    if not ru or _READING.get() is not None or p["score"] - ru["score"] > ASK_BACK_MARGIN:
        return None
    parts = [i for i, (a, b) in enumerate(zip(p["tables"], ru["tables"])) if a != b]
    if not parts or any(_term_settles(slot_results[i], p["tables"][i], ru["tables"][i]) for i in parts):
        return None
    for i in parts:          # each reading needs a column that really fits this part (else it is no reading)
        fit = best_column_by_table(tenant_id, connection_id, vectors[slot_results[i]["slot_text"]],
                                   [p["tables"][i], ru["tables"][i]])
        if min(fit.get(p["tables"][i], 0.0), fit.get(ru["tables"][i], 0.0)) < ASK_BACK_MIN_COLUMN:
            return None
    names = _business_names(tenant_id, [t for i in parts for t in (p["tables"][i], ru["tables"][i])])
    choices, said = [], []
    for plan_tables, other in ((p["tables"], ru["tables"]), (ru["tables"], p["tables"])):
        words, teach, cols = [], None, []
        for i in parts:
            tid = plan_tables[i]
            best = score_columns(tenant_id, connection_id, vectors[slot_results[i]["slot_text"]], glossary_matches,
                                 table_ids=[tid], limit=1)
            what = _column_words(tenant_id, tid, best[0]["column_name"]) if best else None
            cols.append((what or "").strip().lower())
            words.append(f"{what} in {names.get(tid, 'another table')}" if what else names.get(tid, "another table"))
            if len(parts) == 1:          # what a person may teach -- these words mean this column
                teach = {"phrase": slot_results[i]["slot_text"], "table_id": tid,
                         "column_name": best[0]["column_name"] if best else None}
        said.append(cols)
        prefer = sorted({plan_tables[i] for i in parts})
        choices.append({"words": "; ".join(words), "teach": teach,
                        "reading": {"prefer": prefer, "avoid": sorted({other[i] for i in parts} - set(prefer))}})
    if choices[0]["words"] == choices[1]["words"] or (all(said[0]) and said[0] == said[1]):
        return None    # the same words -- or the same column words in two tables (Race in dim_patient and in
        #                wide_claim on Synthea's Reporting layer: the same data) -- would not help anyone choose
    return {"mode": "ask_back", "choices": choices,
            "reason": "I can read this question two ways. Which do you mean?"}


def single_reading(tenant_id: str, connection_id: Optional[str], slot: Dict[str, Any], vector: List[float],
                   glossary_matches: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """for a ONE-PART question (s09 on Synthea is one): the table chosen as before (the part's best table by its
    description) stays, unless (a) a reading was chosen -> its table first, the avoided one dropped
    ({"table": entry, "columns": [...]}), or (b) two readings -> the ask-back result: another of the part's candidate
    tables fits within ASK_BACK_MARGIN of it, or fits BETTER (the descriptions pick one table, the columns another --
    s09: Payers by description, the Encounters' payer coverage by column), each scored by the better of its best
    column and its own match as the whole-question plan scores them, and no signed-off term settles it.
    None: nothing changes."""
    import ask_plan
    tables = slot.get("tables") or []
    if not tables:
        return None
    chosen = _READING.get()
    if chosen:
        avoid, prefer = set(chosen.get("avoid") or []), [t for t in chosen.get("prefer") or []]
        keep = [t for t in tables if t["table_id"] not in avoid] or tables
        pick = next((t for p in prefer for t in keep if t["table_id"] == p), None)
        if pick is None:
            extra = _table_entries(tenant_id, [p for p in prefer if p not in {t["table_id"] for t in keep}][:1])
            pick = next(iter(extra.values()), None)
        if pick is None or pick["table_id"] == tables[0]["table_id"]:
            return None
        return {"table": pick, "columns": score_columns(tenant_id, connection_id, vector, glossary_matches,
                                                        table_ids=[pick["table_id"]])}
    cand = [t["table_id"] for t in tables[:ask_plan.MAX_PER_PART]]
    best = best_column_by_table(tenant_id, connection_id, vector, cand)
    own = {t["table_id"]: float(t.get("similarity") or 0.0) for t in tables}
    fit = {t: max(best.get(t, 0.0), own.get(t, 0.0)) for t in cand}
    top = tables[0]["table_id"]
    others = sorted(((v, t) for t, v in fit.items() if t != top), reverse=True)
    if not others or fit[top] < ask_plan.MIN_FIT or others[0][0] < ask_plan.MIN_FIT \
            or fit[top] - others[0][0] > ASK_BACK_MARGIN:
        return None
    if _term_settles(slot, top, others[0][1]):
        return None
    return ask_back(tenant_id, connection_id, [slot], {slot["slot_text"]: vector}, glossary_matches,
                    {"tables": [top], "score": 0.0, "runner_up": {"tables": [others[0][1]], "score": 0.0}})


# ---------------------------------------------------------------------------------------------------------------------
# a second table hidden in a VALUE or a CONDITION. A question split into ONE part names one table
# outright; "How many encounters did Medicare pay for?" also needs the payers table ("Medicare" is a payer's name), and
# "... encounters that had at least one procedure?" the procedures table. Each becomes a part of its own (a filter),
# so the whole-question plan joins the two -- before, the model rightly said no column fitted, and declined.
# ---------------------------------------------------------------------------------------------------------------------
HINT_MIN_CHARS = 4          # a value shorter than this ("MA", "F") is a code, not a name a person types
MAX_HIDDEN_PARTS = 2
_CONDITION = re.compile(r"\b(?:had|has|have|having|with|without)\s+(?:at\s+least\s+one|one\s+or\s+more|any|an?|no)\s+"
                        r"([A-Za-z][A-Za-z\- ]*)")


def _one(word: str) -> str:
    """One of it: 'procedures' -> 'procedure', 'allergies' -> 'allergy' (a plain rule; names are compared both ways)."""
    w = word.strip().lower().replace("_", " ")
    if w.endswith("ies"):
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") and not w.endswith("ss") else w


def value_hints(question: str, values: List[Tuple[str, str, List[Any]]]) -> List[Tuple[str, str, str]]:
    """(table, column, value) for each profiled value the question names. Only a name-shaped value counts -- capitals
    and small letters, 4 characters or more ("Medicare", "Worcester County"), never a code ("F", "NO_INSURANCE",
    "emergency"), an id or a number -- and only as the person wrote it, a whole word. A value of two tables settles
    nothing."""
    found: Dict[str, set] = {}
    where: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
    for table_id, column, vals in values:
        for v in vals or []:
            s = str(v).strip()
            if len(s) < HINT_MIN_CHARS or not re.search(r"[A-Z]", s) or not re.search(r"[a-z]", s):
                continue
            if re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", question):
                found.setdefault(s, set()).add(table_id)
                where[(s, table_id)] = (table_id, column, s)
    out = []
    for s, tables in found.items():
        if len(tables) == 1 and not any(s != o and s in o for o in found):     # inside a longer value: that one counts
            out.append(where[(s, next(iter(tables)))])
    return out


def condition_hints(question: str, tables: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    """(table, the words) for each "had / has / with / without at least one / any / a / no X" whose X names exactly one
    table (its name or business name, one or many of it)."""
    names = {tid: {_one(n) for n in ns if n} for tid, ns in tables.items()}
    out = []
    for m in _CONDITION.finditer(question):
        words = m.group(1).split()
        for k in (3, 2, 1):
            if len(words) < k:
                continue
            phrase = " ".join(words[:k])
            hit = [tid for tid, ns in names.items() if _one(phrase) in ns]
            if len(hit) == 1:
                out.append((hit[0], phrase))
                break
    return out


def _hint_values(tenant_id: str, connection_id: Optional[str]) -> List[Tuple[str, str, List[Any]]]:
    """The latest profiled value list of each column Ask may use -- only where the workspace lets the AI see sample
    values, and never a column holding personal data."""
    if not governance.llm_call_allowed(tenant_id, requires_samples=True):
        return []
    rows = database.fetch_all(
        f"""
        SELECT DISTINCT ON (p.table_id, p.column_name) p.table_id, p.column_name, p.attribute_value
        FROM profiling_results p
        JOIN governed_context_column gc ON gc.table_id = p.table_id AND gc.column_name = p.column_name
        JOIN table_metadata t ON t.table_id = p.table_id
        JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
        LEFT JOIN semantic_column_metadata s ON s.table_id = p.table_id AND s.column_name = p.column_name
        WHERE gc.tenant_id = :tid AND (:cid IS NULL OR t.connection_id = :cid) AND gc.ai_eligible = TRUE
          AND p.attribute_id = 'distinct_values' AND s.pii_category IS NULL
          {_reporting_filter(tenant_id)}
        ORDER BY p.table_id, p.column_name, p.profiled_at DESC
        """, {"tid": tenant_id, "cid": connection_id})
    out = []
    for r in rows:
        try:
            vals = json.loads(r["attribute_value"])
        except (TypeError, ValueError):
            continue
        if isinstance(vals, list):
            out.append((r["table_id"], r["column_name"], vals))
    return out


def _hint_tables(tenant_id: str, connection_id: Optional[str]) -> Dict[str, List[str]]:
    """The tables Ask may be offered: {table id: [its name, its business name]}."""
    rows = database.fetch_all(
        f"""
        SELECT gc.table_id, t.table_name, s.business_name
        FROM governed_context_table gc
        JOIN table_metadata t ON t.table_id = gc.table_id
        JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
        LEFT JOIN semantic_table_metadata s ON s.table_id = gc.table_id
        WHERE gc.tenant_id = :tid AND (:cid IS NULL OR t.connection_id = :cid) AND gc.ai_eligible = TRUE
          AND gc.embedding_vector IS NOT NULL
          {_reporting_filter(tenant_id)}
        """, {"tid": tenant_id, "cid": connection_id})
    return {r["table_id"]: [r["table_name"], r["business_name"] or r["table_name"].replace("_", " ")] for r in rows}


def hidden_parts(tenant_id: str, connection_id: Optional[str], question: str, tops: set,
                 parts: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """The extra parts of a question: [{"slot_type": "filter", "text": ..., "table_id": ..., "why": ...}] -- never a
    table a part already leads with (`tops`), never a value the split already made a part of (`parts`: the parts' words
    when there are several), at most MAX_HIDDEN_PARTS."""
    tables = _hint_tables(tenant_id, connection_id)
    out: List[Dict[str, Any]] = []
    seen = set(tops)
    for tid, column, value in value_hints(question, _hint_values(tenant_id, connection_id)):
        if tid in seen or tid not in tables or any(value in p for p in parts or []):
            continue
        seen.add(tid)
        out.append({"slot_type": "filter", "table_id": tid, "why": f"'{value}' is a value of it",
                    "text": f"{tables[tid][-1]} {_column_words(tenant_id, tid, column)} {value}"})
    for tid, words in condition_hints(question, tables):
        if tid in seen:
            continue
        seen.add(tid)
        out.append({"slot_type": "filter", "table_id": tid, "why": f"'{words}' names it", "text": tables[tid][-1]})
    return out[:MAX_HIDDEN_PARTS]


def leave_to_hidden_parts(slot: Dict[str, Any], hidden: set) -> Dict[str, Any]:
    """The question's main part leaves a hidden part's table to that part (else the plan, which prefers the fewest
    tables, puts everything on the payers table) -- never leaving it with no table."""
    kept = [t for t in slot.get("tables") or [] if t["table_id"] not in hidden]
    return {**slot, "tables": kept or slot.get("tables") or [],
            "term_tables": [t for t in slot.get("term_tables") or [] if t not in hidden]}


def plan_slots(tenant_id: str, connection_id: Optional[str], slot_results: List[Dict[str, Any]],
               vectors: Dict[str, List[float]], glossary_matches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """J1 + J2: each part's candidate tables (its own top tables), each scored by the better of its best column and
    its own match; then ONE plan for the whole question (ask_plan.plan). Each part's planned table is
    put first (Layer 4 takes the first) with that table's columns. All parts on one table -> a one-table answer.
    No plan covers the question -> the parts keep their former choice (unchanged behaviour)."""
    import ask_plan
    fits: List[Dict[str, float]] = []
    every: List[str] = []
    for s in slot_results:
        vec = vectors[s["slot_text"]]
        # the part's candidates are ITS OWN top tables (by their descriptions); their columns decide between them. A
        # column elsewhere never pulls a table in: on Synthea the providers table's stored counter "encounters" and
        # the encounters table's payer-ID column matched "number of encounters" / "payer" best, and answered wrongly
        cand = [t["table_id"] for t in (s.get("tables") or [])[:ask_plan.MAX_PER_PART]]
        # a signed-off term matched in this part brings its table in -- on Synthea "by payer" was
        # planned through payer_transitions while the vocabulary said "Payer = payers.name", and the AI declined
        term_tables = [t for t in dict.fromkeys(s.get("term_tables") or []) if t]
        cand += [t for t in term_tables if t not in cand]
        best = best_column_by_table(tenant_id, connection_id, vec, cand)
        # the table's own match counts too: "how many encounters" is about the encounters table, not about a
        # column called "encounters" somewhere else
        own = {t["table_id"]: float(t.get("similarity") or 0.0) for t in (s.get("tables") or [])}
        f = {t: max(best.get(t, 0.0), own.get(t, 0.0)) for t in cand if t in best or t in own or t in term_tables}
        top = max(f.values() or [0.0])
        for t in term_tables:               # the business's word decides, a little ahead of description alone
            f[t] = min(1.0, max(f.get(t, 0.0), top) + TERM_PLAN_BOOST)
        chosen = _READING.get()             # the reading the person chose decides, as a signed-off term does
        if chosen:
            kept = {t: v for t, v in f.items() if t not in set(chosen.get("avoid") or [])}
            f = kept or f
            for t in chosen.get("prefer") or []:
                if t in f:
                    f[t] = min(1.0, max(f.values()) + TERM_PLAN_BOOST)
        fits.append(f)
        every += cand
    conn_of, graphs = ask_plan.load_graphs(tenant_id, every)
    p = ask_plan.plan(fits, conn_of, graphs)
    if p is None:
        return {"mode": "multi_table", "slots": slot_results, "plan": None}
    back = ask_back(tenant_id, connection_id, slot_results, vectors, glossary_matches, p)
    if back:
        return back
    known = {t["table_id"] for s in slot_results for t in (s.get("tables") or [])}
    entries = _table_entries(tenant_id, [t for t in dict.fromkeys(p["tables"]) if t not in known])
    for s, f, tid in zip(slot_results, fits, p["tables"]):
        entry = next((t for t in (s.get("tables") or []) if t["table_id"] == tid), None) or \
            next((t for x in slot_results for t in (x.get("tables") or []) if t["table_id"] == tid), None) or \
            entries.get(tid) or {"unit": "table", "table_id": tid, "compiled_summary": None, "similarity": 0.0,
                                 "score": 0.0, "trust_score": 0.5}
        entry = {**entry, "similarity": max(float(entry.get("similarity") or 0.0), f.get(tid, 0.0))}
        s["tables"] = [entry] + [t for t in (s.get("tables") or []) if t["table_id"] != tid]
        s["columns"] = score_columns(tenant_id, connection_id, vectors[s["slot_text"]], glossary_matches,
                                     table_ids=[tid])
    info = {"tables": list(dict.fromkeys(p["tables"])), "bridges": sorted(p["bridges"]), "score": p["score"],
            "options": p.get("options")}
    if p["single"]:
        merged: Dict[str, Dict[str, Any]] = {}
        for s in slot_results:
            for c in s["columns"]:
                if c["column_name"] not in merged or c["score"] > merged[c["column_name"]]["score"]:
                    merged[c["column_name"]] = c
        return {"mode": "single_table", "table": slot_results[0]["tables"][0],
                "columns": sorted(merged.values(), key=lambda c: c["score"], reverse=True), "plan": info}
    return {"mode": "multi_table", "slots": slot_results, "plan": info}


# ---------------------------------------------------------------------------
# Metrics -- precedence unit, high-confidence bypass
# ---------------------------------------------------------------------------
def check_metric_match(tenant_id: str, connection_id: Optional[str], question_vector: List[float]) -> Dict[str, Any]:
    row = database.fetch_one(
        """
        SELECT m.metric_id, m.metric_name, m.searchable_text, m.trust_score,
               m.embedding_vector <=> CAST(:qvec AS vector) AS distance
        FROM metric_metadata m
        WHERE m.tenant_id = :tid AND m.active_flag = TRUE AND m.ai_eligible = TRUE
          AND m.embedding_vector IS NOT NULL
          AND m.base_table_id IN (
              SELECT t.table_id FROM table_metadata t
              JOIN connection_metadata c ON c.connection_id = t.connection_id AND c.active_flag = TRUE
              WHERE :cid IS NULL OR t.connection_id = :cid
          )
        ORDER BY distance ASC
        LIMIT 1
        """,
        {"tid": tenant_id, "cid": connection_id, "qvec": _vec_literal(question_vector)},
    )
    if not row:
        return {"bypass": None, "moderate": None}
    similarity = max(0.0, min(1.0, 1.0 - float(row["distance"])))
    metric_out = {
        "metric_id": row["metric_id"], "metric_name": row["metric_name"],
        "searchable_text": row["searchable_text"], "trust_score": row["trust_score"], "similarity": round(similarity, 4),
    }
    if similarity >= METRIC_BYPASS_SIMILARITY:
        return {"bypass": metric_out, "moderate": None}
    if similarity >= METRIC_MODERATE_SIMILARITY:
        return {"bypass": None, "moderate": metric_out}
    return {"bypass": None, "moderate": None}


def fetch_fact_candidates(tenant_id: str, connection_id: Optional[str], question_vector: List[float],
                          k: int = TOP_K_CANDIDATES) -> List[Dict[str, Any]]:
    """
    the fact_bypass extension named as the
    actual next real step -- Profile Facts have existed in
    intelligence_fact, live, but nothing retrieved them at
    question-answering time until this function. Mirrors check_metric_
    match() exactly (same top-1 cosine-similarity query shape, same
    0.85/0.60 threshold split).

    One real addition beyond the metric mirror, deliberate, not an
    oversight: a defense-in-depth ai_eligible RE-CHECK at retrieval
    time, via governed_context_table/governed_context_column, even
    though facts_layer.py's own extraction already required ai_eligible
    at CAPTURE time. Approval can be revoked AFTER a fact was
    extracted -- the fact row itself doesn't know that happened, so
    retrieval re-verifies rather than trusting a stale approval baked in
    at capture time. Same "check every level independently, never trust
    a prior check" discipline already established
    elsewhere in this project. Table-level facts (row_count -- no
    column_name) only need the table check; column-level facts need
    both.
    """
    # REAL gap, found building Job 3a and
    # verified live before fixing -- this used to JOIN every source row
    # and filter each one independently, so a multi-source fact (a Job 3a
    # group_aggregate fact has a grouping_key AND a measure source)
    # still matched as long as ANY one of its source rows passed. Revoking
    # nl2sql on the measure column (or the grouping key) left the fact
    # fully servable. Now: at least one source on this connection, and NO
    # source anywhere that fails its table or column check
    # "both the grouping key AND the measure must independently pass,"
    # enforced at retrieval, not just at extraction. A missing
    # governed_context row counts as a failure (IS NOT TRUE), same as the
    # old inner JOIN implicitly required.
    #
    # Also re-checks sample_data_consent at retrieval time for the
    # fact subtypes whose text contains literal column VALUES
    # (distinct_values, and Job 3a's group labels) -- consent can be
    # revoked after extraction, same reasoning as the ai_eligible
    # re-check above. Profile distinct_values facts had this gap too.
    consent = governance.sample_data_allowed(tenant_id)
    # answer-time staleness ceiling. A fact older than its
    # type's limit is filtered out IN the query (not after picking the top-1),
    # so a fresh, still-qualifying fact can win instead; if none qualifies,
    # the question falls through to normal live answering -- design.
    import facts_layer
    cutoffs = facts_layer.staleness_cutoffs(tenant_id)
    fresh_clauses, fresh_params = [], {}
    for i, (ft, cutoff) in enumerate(sorted(cutoffs.items())):
        fresh_params[f"ft{i}"] = ft
        if cutoff is not None:
            fresh_params[f"cut{i}"] = cutoff
            fresh_clauses.append(f"(f.fact_type = :ft{i} AND f.computed_at >= :cut{i})")
        else:
            fresh_clauses.append(f"f.fact_type = :ft{i}")
    known = ", ".join(f":ft{i}" for i in range(len(cutoffs)))
    freshness_sql = f"(f.fact_type NOT IN ({known}) OR " + " OR ".join(fresh_clauses) + ")"
    rows = database.fetch_all(
        f"""
        SELECT f.fact_id, f.fact_text, f.fact_value, f.fact_type, f.fact_subtype, f.searchable_text, f.computed_at,
               f.recommended, f.embedding_vector <=> CAST(:qvec AS vector) AS distance
        FROM intelligence_fact f
        WHERE f.tenant_id = :tid AND f.active_flag = TRUE AND f.is_reviewed = TRUE
          AND f.embedding_vector IS NOT NULL
          AND f.fact_type <> 'metric_value'  -- DECISIONS.md #174: served via metric_bypass, never via fact_bypass
          AND {freshness_sql}
          AND (:consent OR f.fact_subtype NOT IN ('distinct_values', 'group_count', 'group_aggregate'))
          AND EXISTS (
              SELECT 1 FROM intelligence_fact_source s
              JOIN connection_metadata cm ON cm.connection_id = s.connection_id AND cm.active_flag = TRUE
              WHERE s.fact_id = f.fact_id AND (:cid IS NULL OR s.connection_id = :cid)
          )
          AND NOT EXISTS (
              SELECT 1 FROM intelligence_fact_source s
              LEFT JOIN governed_context_table gct ON gct.table_id = s.table_id AND gct.tenant_id = f.tenant_id
              LEFT JOIN governed_context_column gcc
                  ON gcc.table_id = s.table_id AND gcc.column_name = s.column_name AND gcc.tenant_id = f.tenant_id
              WHERE s.fact_id = f.fact_id
                AND (gct.ai_eligible IS NOT TRUE OR (s.column_name IS NOT NULL AND gcc.ai_eligible IS NOT TRUE))
          )
        ORDER BY distance ASC
        LIMIT :k
        """,
        {"tid": tenant_id, "cid": connection_id, "qvec": _vec_literal(question_vector), "consent": consent,
         "k": k, **fresh_params},
    )
    # top-k, not top-1 -- facts-first routing hands every
    # plausible candidate to the checked-answer step, not just the nearest.
    # Every candidate passed the SAME governance/consent/freshness filters above.
    out = []
    for row in rows:
        similarity = max(0.0, min(1.0, 1.0 - float(row["distance"])))
        out.append({
            "fact_id": row["fact_id"], "fact_text": row["fact_text"], "fact_value": row["fact_value"],
            "fact_type": row["fact_type"], "fact_subtype": row["fact_subtype"],
            "searchable_text": row["searchable_text"], "similarity": round(similarity, 4),
            "computed_at": row["computed_at"], "recommended": bool(row["recommended"]),
        })
    return out


def check_fact_match(tenant_id: str, connection_id: Optional[str], question_vector: List[float]) -> Dict[str, Any]:
    """original top-1 bypass/moderate shape, kept for the SQL path's
    fact_context and for any caller of the old contract."""
    cands = fetch_fact_candidates(tenant_id, connection_id, question_vector, k=1)
    if not cands:
        return {"bypass": None, "moderate": None}
    fact_out = {k: v for k, v in cands[0].items() if k != "fact_value"}
    similarity = fact_out["similarity"]
    if similarity >= FACT_BYPASS_SIMILARITY:
        return {"bypass": fact_out, "moderate": None}
    if similarity >= FACT_MODERATE_SIMILARITY:
        return {"bypass": None, "moderate": fact_out}
    return {"bypass": None, "moderate": None}


# ---------------------------------------------------------------------------
# Structural / join confidence (corrected -- see module docstring)
# ---------------------------------------------------------------------------
def join_confidence(tenant_id: str, table_id_a: str, table_id_b: str) -> Dict[str, Any]:
    """CONFIRMED/SUGGESTED via is_reviewed, REJECTED excluded entirely by
    active_flag=TRUE in the WHERE clause -- see module docstring's
    correction vs original "status" language. Checks both
    directions (a->b and b->a), since source/target is directional but
    "is there a known join between these two tables" isn't."""
    row = database.fetch_one(
        """
        SELECT is_reviewed, source_table_id, source_column, target_table_id, target_column, cardinality
        FROM table_relationship_metadata
        WHERE tenant_id = :tid AND active_flag = TRUE
          AND ((source_table_id = :a AND target_table_id = :b) OR (source_table_id = :b AND target_table_id = :a))
        ORDER BY is_reviewed DESC, confidence_score DESC NULLS LAST
        LIMIT 1
        """,
        {"tid": tenant_id, "a": table_id_a, "b": table_id_b},
    )
    if not row:
        return {"status": "none", "score": 0.0}
    # which table holds which column -- the lookup checks both directions, so "table_a.source_column"
    # named the wrong table whenever the relationship points from b to a
    sides = {"source_table_id": row["source_table_id"], "source_column": row["source_column"],
             "target_table_id": row["target_table_id"], "target_column": row["target_column"],
             "cardinality": row["cardinality"]}
    if row["is_reviewed"]:
        return {"status": "confirmed", "score": 1.0, **sides}
    return {"status": "suggested", "score": 0.5, **sides}


def _cardinality_sanity_check(table_id: str, column_name: str) -> Optional[int]:
    """Free cardinality sanity check -- surfaces the join column's
    already-profiled distinct_count for Layer 4 to reason about (e.g. a
    proposed join key with distinct_count == row_count looks like a real
    key; one far lower looks suspicious), never a hard gate here."""
    import profiling
    rows = profiling.get_latest_profile(table_id)
    for r in rows:
        if r["column_name"] == column_name and r["attribute_name"] == "distinct_count":
            try:
                return int(r["attribute_value"])
            except (TypeError, ValueError):
                return None
    return None


# ---------------------------------------------------------------------------
# Per-question audit logging
# ---------------------------------------------------------------------------
def log_retrieval_to_audit(tenant_id: str, question: str, result: Dict[str, Any], execution_time_ms: int) -> None:
    """
    Writes to `ai_query_log` -- dormant since before this session
    (schema-only, prepped for Phase 15's SQL Agent: `generated_sql`/
    `executed_sql`/`documents_used` all exist but nothing ever wrote a
    row). This is its first real writer. `intent='retrieval_only'`
    deliberately, since Layer 3 alone doesn't generate or execute SQL yet
    (that's Layer 4/5) -- `generated_sql`/`executed_sql` stay NULL for the
    same reason, so a future full NL2SQL entry is visibly distinguishable
    from a retrieval-only one by `intent` alone, not by guessing from
    which columns are populated.

    Called for EVERY real `retrieve()` invocation, including a declined
    one (governance-blocked query attempts are themselves a governance-
    relevant event worth a row, at zero cost/tokens) -- not only
    successful ones.
    """
    mode = result.get("mode")
    status = {"declined": "blocked", "no_confident_match": "no_match"}.get(mode, "success")

    if mode == "single_table":
        table = result.get("table")
        tables_used = table["table_id"] if table else None
    elif mode == "multi_table":
        tables_used = ",".join(
            s["tables"][0]["table_id"] for s in result.get("slots", []) if s.get("tables")
        ) or None
    elif mode == "no_confident_match":
        bc = result.get("best_candidate")
        tables_used = bc["table_id"] if bc else None
    elif mode == "metric_bypass":
        tables_used = None  # a metric, not a table -- metric_id lives in result["metric"], not this column
    else:  # declined
        tables_used = None

    database.execute(
        """
        INSERT INTO ai_query_log
            (query_id, tenant_id, question, intent, tables_used, model_name, status, execution_time_ms)
        VALUES
            (:query_id, :tenant_id, :question, 'retrieval_only', :tables_used, :model_name, :status, :execution_time_ms)
        """,
        {
            "query_id": f"query_{uuid.uuid4().hex[:12]}", "tenant_id": tenant_id, "question": question,
            "tables_used": tables_used, "model_name": result.get("model"), "status": status,
            "execution_time_ms": execution_time_ms,
        },
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Facts-first routing
# ---------------------------------------------------------------------------
_VALUE_BEARING = ("distinct_values", "group_count", "group_aggregate", "min_max", "row_count", "metric_value")


def get_routing_config(tenant_id: str):
    """(policy, fact_router.Thresholds, narration_mode) for this tenant. No
    fact_routing_config row -> deployment defaults
    facts_only, safe by default -- no SQL against source data until a
    tenant opts in; plus fact_router's placeholder thresholds until
    calibrate_facts.py sets real ones).: narration_mode
    defaults to 'auto' the same way -- NULL means "use the default", not
    "narration is off"."""
    import fact_router
    row = database.fetch_one(
        "SELECT answer_policy, fact_bypass_similarity, fact_floor_similarity, direct_bypass_disabled, narration_mode "
        "FROM fact_routing_config WHERE tenant_id = :tid", {"tid": tenant_id})
    th = fact_router.Thresholds(metric_bypass=METRIC_BYPASS_SIMILARITY)
    if not row:
        return fact_router.DEFAULT_POLICY, th, "auto"
    if row["fact_bypass_similarity"] is not None:
        th.fact_bypass = float(row["fact_bypass_similarity"])
    if row["fact_floor_similarity"] is not None:
        th.fact_floor = float(row["fact_floor_similarity"])
    if row["direct_bypass_disabled"]:
        th.fact_bypass = None
    return fact_router.normalize_policy(row["answer_policy"]), th, (row["narration_mode"] or "auto")


def set_answer_policy(tenant_id: str, policy: str, actor: Optional[str] = None) -> None:
    """the one writer for the answer policy -- until now
    `answer_policy` had no setter anywhere, so the only way to turn on the
    dynamic fallback was hand-written SQL against fact_routing_config. Same
    UPSERT shape as set_narration_mode(); leaves every other column of an
    existing row (thresholds from calibrate_facts.py included) untouched.

      facts_only   pre-built facts/metrics only; declines otherwise (deployment default)
      facts_first  pre-built facts/metrics first, then falls back to searching the tables
      sql_first    legacy: direct bypass only, everything else to SQL"""
    import fact_router
    if policy not in fact_router.POLICIES:
        raise ValueError(f"answer_policy must be one of {fact_router.POLICIES}")
    database.execute(
        """
        INSERT INTO fact_routing_config (tenant_id, answer_policy, updated_by, updated_at)
        VALUES (:tid, :policy, :actor, now())
        ON CONFLICT (tenant_id) DO UPDATE SET
            answer_policy = EXCLUDED.answer_policy, updated_by = EXCLUDED.updated_by, updated_at = EXCLUDED.updated_at
        """, {"tid": tenant_id, "policy": policy, "actor": actor})


def set_narration_mode(tenant_id: str, mode: str, actor: Optional[str] = None) -> None:
    """the one writer for this setting -- an UPSERT into
    fact_routing_config, same shape as calibrate_facts.py's own
    write_calibration(), so a tenant with no row yet gets one created
    rather than needing a separate provisioning step."""
    if mode not in ("auto", "llm", "template"):
        raise ValueError("narration_mode must be one of 'auto', 'llm', 'template'")
    database.execute(
        """
        INSERT INTO fact_routing_config (tenant_id, narration_mode, updated_by, updated_at)
        VALUES (:tid, :mode, :actor, now())
        ON CONFLICT (tenant_id) DO UPDATE SET
            narration_mode = EXCLUDED.narration_mode, updated_by = EXCLUDED.updated_by, updated_at = EXCLUDED.updated_at
        """, {"tid": tenant_id, "mode": mode, "actor": actor})


def _metric_candidate(tenant_id: str, metric: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A below-bypass metric as a checked-answer candidate: only if its
    precomputed value exists and is within the freshness limit
    no live recompute during retrieval."""
    import facts_layer
    vf = facts_layer.get_metric_value_fact(tenant_id, metric["metric_id"])
    if not vf or facts_layer.is_stale("metric_value", vf["computed_at"], facts_layer.staleness_cutoffs(tenant_id)):
        return None
    return {"fact_id": f"metric:{metric['metric_id']}", "fact_text": vf["fact_text"],
            "fact_value": vf.get("fact_value"), "fact_type": "metric_value", "fact_subtype": "metric_value",
            "similarity": metric["similarity"], "computed_at": vf["computed_at"], "metric": metric}


def _narrate_direct_fact(tenant_id: str, question: str, top: Dict[str, Any], fact_cands: List[Dict[str, Any]],
                         narration_mode: str, vocabulary: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """a direct (>= fact_bypass similarity) match is
    already CERTAIN -- unlike the adjudicated band, there is no doubt the
    fact answers the question. What was missing was adaptation: the raw
    fact_text is a fixed, pre-written sentence, never adapted to the
    actual question's wording and never combined with any of the OTHER
    candidate facts sitting right next to it in fact_cands. This reuses
    adjudicate_fact_answer() -- the exact same LLM-narrate-then-
    deterministically-check machinery the adjudicated band already relies
    on (principle: one choke point, not a second narrator) -- so a
    narrated direct answer is held to the identical standard: the LLM may
    only select and phrase, fact_answer_check.py still verifies every
    number in the answer traces back to a cited fact.

    Three modes:
      'template' -- never calls the LLM. Returns None so the caller falls
        back to the plain, human-readable fact_text -- always a complete,
        well-formed sentence (Job 1/3a write facts that way already), so
        this is the guaranteed floor: never gibberish, never a raw data
        dump, regardless of mode.
      'llm' -- always attempts narration over every candidate in
        fact_cands (not just the top one), so it can genuinely combine
        related facts, subject to the SAME governance.llm_call_allowed()
        consent gate adjudicate_fact_answer() already enforces (a
        narration MODE setting can't override a data-exposure consent
        setting) -- on any failure (gate closed, or the number-check
        rejects the answer), returns None so the caller falls back to
        'template' behavior for that one answer. A narration failure here
        is never evidence the FACT is wrong -- only that the phrasing
        attempt didn't check out -- so falling back is always correct,
        never a hard error.
      'auto' (default) -- identical to 'llm', except it skips the LLM call
        entirely, at zero cost, when there is only one usable candidate
        with nothing else nearby to combine -- there is nothing a
        narration call could add over the fact's own already-readable
        text in that case, so the safe default never spends a call
        without a reason to.

    Returns None (caller uses the plain fact_text) or {"fact", "reason",
    "tokens", "cost"} with fact["match"] = "direct_narrated"."""
    if narration_mode == "template":
        return None
    if narration_mode == "auto" and len(fact_cands) <= 1:
        return None
    adj = adjudicate_fact_answer(tenant_id, question, fact_cands, vocabulary=vocabulary)
    if not adj["accepted"]:
        return None
    cited = adj["facts"]
    ages = [c["computed_at"] for c in cited if c.get("computed_at")]
    fact_payload = {
        "match": "direct_narrated", "fact_id": cited[0]["fact_id"], "fact_text": adj["answer"],
        "answer": adj["answer"], "similarity": top["similarity"],
        "computed_at": min(ages) if ages else None,
        "facts": [_public_fact(c) for c in cited],
    }
    return {"fact": fact_payload, "reason": adj["reason"], "tokens": adj["tokens"], "cost": adj["cost"],
            "vocabulary": adj.get("vocabulary") or []}


def adjudicate_fact_answer(tenant_id: str, question: str, candidates: List[Dict[str, Any]],
                           vocabulary: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """The checked answer step. One chat call via chat_llm.call_chat (logged
    to ai_prompt_log), then fact_answer_check's DETERMINISTIC checks:
    cited ids must be candidates, and every number in the answer must
    already appear in the cited facts. The LLM selects and phrases; it
    never computes. Returns {"accepted", "reason", "answer", "facts",
    "tokens", "cost"}.

    Gated by llm_call_allowed(requires_samples=True): fact contents are real
    values from the data (group labels, sums, min/max), and this sends them
    to a cloud model -- a different exposure from embedding a descriptor.
    A tenant without METADATA_AND_SAMPLES still gets DIRECT fact answers
    (no LLM involved); it just skips this step."""
    import fact_answer_check as fac
    out = {"accepted": False, "reason": "", "answer": None, "facts": [], "tokens": 0, "cost": 0.0, "vocabulary": []}
    if not governance.llm_call_allowed(tenant_id, requires_samples=True):
        out["reason"] = "checked answers need llm_mode METADATA_AND_SAMPLES (fact contents are data values)"
        return out
    subjects = candidate_subjects(candidates)  # what each candidate is about
    cands = [fac.CandidateFact(c["fact_id"], c["fact_text"],
                               c["fact_value"] if isinstance(c.get("fact_value"), str) else json.dumps(c.get("fact_value"), default=str),
                               str(c.get("computed_at") or ""), c.get("similarity"), subject=subjects.get(c["fact_id"]))
             for c in candidates]
    given, left_out = vocabulary_for_candidates(vocabulary, candidates)  # only terms a candidate is built on
    out["vocabulary"] = [v["term"] for v in given]
    msgs = fac.build_messages(question, cands, vocabulary=given)  # the business's words too
    try:
        res = chat_llm.call_chat(tenant_id, msgs[0]["content"], msgs[1]["content"], max_tokens=400, temperature=0.0,
                                 log_context={"purpose": "fact_adjudication", "table_id": None, "column_name": None,
                                              "context_manifest": {"candidate_fact_ids": [c.fact_id for c in cands],
                                                                   "business_vocabulary": [v["term"] for v in given],
                                                                   "business_vocabulary_not_relevant": [v["term"] for v in left_out]}})
    except Exception as exc:  # noqa: BLE001 -- a failed call is "not answerable", never an error to the person
        import public_errors  # the call's own error text (HTTP body, endpoint) goes to the log only
        out["reason"] = public_errors.public_message("The answer check could not be reached, so the facts were not used.", exc)
        return out
    out["tokens"], out["cost"] = res.get("tokens", 0), res.get("cost") or 0.0
    chk = fac.parse_and_validate(res.get("text") or "", question, cands)
    out["reason"] = chk.reason
    if chk.accepted:
        by_id = {c["fact_id"]: c for c in candidates}
        out.update(accepted=True, answer=chk.answer, facts=[by_id[i] for i in chk.fact_ids])
    elif chk.unsupported_numbers:
        out["reason"] += f" {chk.unsupported_numbers}"
    return out


def _public_fact(c: Dict[str, Any]) -> Dict[str, Any]:
    return {k: c.get(k) for k in ("fact_id", "fact_text", "fact_type", "fact_subtype", "similarity", "computed_at")}


def log_fact_routing(tenant_id: str, question: str, result: Dict[str, Any]) -> None:
    """One fact_answer_log row per routed question
    the real-traffic source for re-measuring the facts hit rate, and the
    fact-miss list that says which Job 3b materializations are worth building."""
    r = result.get("routing")
    if not r:
        return
    database.execute(
        "INSERT INTO fact_answer_log (tenant_id, question, answer_policy, route_action, mode, match_kind, "
        "chosen_ids, candidates, check_reason, is_fact_miss) "
        "VALUES (:tid, :q, :pol, :act, :mode, :mk, :ids, CAST(:cands AS JSONB), :why, :miss)",
        {"tid": tenant_id, "q": question, "pol": r["policy"], "act": r["action"], "mode": result.get("mode"),
         "mk": r.get("match"), "ids": r.get("chosen_ids") or None, "cands": json.dumps(r.get("candidates") or []),
         "why": r.get("check_reason"), "miss": bool(r.get("fact_miss"))},
    )


def retrieve(tenant_id: str, connection_id: Optional[str], question: str) -> Dict[str, Any]:
    """
    Layer 3's entry point. Returns a structured dict for a future Layer 4
    to consume -- does NOT generate SQL, does NOT execute anything.

    connection_id is OPTIONAL: pass a specific
    connection_id to scope retrieval to it, or None to search every
    ACTIVE connection under the tenant at once -- the person asking a
    question no longer has to already know which database holds the
    answer. Every downstream layer already resolves a table's real
    connection per-table, so this was a retrieval-query change,
    not an architecture change.

    Shape:
    {
      "mode": "declined" | "metric_bypass" | "single_table" | "multi_table" | "no_confident_match",
      ...mode-specific fields...
    }

    every real invocation now writes to `ai_query_log`
    (dormant since before this session -- first real writer), timed
    end-to-end. Logging failure never blocks the actual result -- same
    fail-safe posture used everywhere else in this codebase.
    """
    start = time.time()
    result = _retrieve_inner(tenant_id, connection_id, question)
    elapsed_ms = int((time.time() - start) * 1000)
    try:
        log_retrieval_to_audit(tenant_id, question, result, elapsed_ms)
    except Exception:  # noqa: BLE001
        logger.warning("log_retrieval_to_audit failed -- not blocking the actual result", exc_info=True)
    try:
        log_fact_routing(tenant_id, question, result)
    except Exception:  # noqa: BLE001
        logger.warning("log_fact_routing failed -- not blocking the actual result", exc_info=True)
    return result


def _retrieve_inner(tenant_id: str, connection_id: Optional[str], question: str) -> Dict[str, Any]:
    _no_cost = {"embed_tokens": 0, "embed_cost_usd": 0.0, "chat_tokens": 0, "chat_cost_usd": 0.0}

    if not governance.llm_call_allowed(tenant_id, requires_samples=False):
        return {"mode": "declined", "reason": "llm_mode is DISABLED for this tenant (DECISIONS.md #85/#87).", **_no_cost}

    # real gap found and closed here -- score_tables()
    # score_columns()/check_metric_match() below all scope their queries
    # to `connection_id` but NONE of them join connection_metadata or
    # check active_flag; only Layer 5's execute-time resolve_execution_
    # connection() checked that. So a question asked against a
    # deactivated connection used to still spend real, billed embedding +
    # chat-decomposition tokens scoring candidates for it, only to fail
    # at the very last step (Layer 5 execution) -- late, confusing, and
    # wasteful. Checked HERE, first, before any billed call, same
    # fail-fast posture as the two checks immediately above/below this one.
    #
    # connection_id is now OPTIONAL -- when the caller
    # doesn't pre-select one, retrieval searches every ACTIVE connection
    # under the tenant (every query below already scopes via `:cid IS
    # NULL OR ...`, own "resolve per-table, never assume one outer
    # connection_id" design already anticipated this). The single-
    # connection existence/active check below still applies unchanged
    # when a connection_id IS given; when it's omitted, the equivalent
    # fail-fast check is "does this tenant have ANY active connection at
    # all" -- declining early rather than burning a billed embedding call
    # against a tenant with nothing to search.
    if connection_id:
        conn_row = database.fetch_one(
            "SELECT active_flag FROM connection_metadata WHERE connection_id = :id AND tenant_id = :tid", {"id": connection_id, "tid": tenant_id}
        )
        if conn_row is None:
            return {"mode": "declined", "reason": f"connection_id '{connection_id}' not found for this tenant.", **_no_cost}
        if not conn_row["active_flag"]:
            return {"mode": "declined", "reason": f"connection_id '{connection_id}' is inactive (active_flag = FALSE).", **_no_cost}
    else:
        active_count = database.fetch_one(
            "SELECT COUNT(*) AS n FROM connection_metadata WHERE tenant_id = :tid AND active_flag = TRUE", {"tid": tenant_id}
        )
        if not active_count or not active_count["n"]:
            return {"mode": "declined", "reason": f"No active connections for tenant '{tenant_id}' to search.", **_no_cost}

    config = get_implementation_config(tenant_id)
    if config is None:
        return {"mode": "declined", "reason": "No active Implementation embedding provider configured for this tenant.", **_no_cost}

    api_key = credential_security.decrypt_credential(config["credential"])
    model, dimensions = config["model"], config["dimensions"]

    question_vector, embed_tokens = _embed(config, question, api_key, model, dimensions)

    metric_result = check_metric_match(tenant_id, connection_id, question_vector)
    fact_cands = fetch_fact_candidates(tenant_id, connection_id, question_vector)
    fact_result = check_fact_match(tenant_id, connection_id, question_vector)  # SQL path's fact_context

    # facts-first routing. One decision point
    # (fact_router.decide) over the three answer sources -- metric values,
    # profile facts, analytical facts -- before any SQL is considered.
    # Replaces "higher of the two bypasses wins", which is exactly
    # what decide() does first; the new part is what happens BELOW bypass.
    import fact_router
    policy, thresholds, narration_mode = get_routing_config(tenant_id)

    def _decide(metric_res, cands):
        m_any = metric_res["bypass"] or metric_res["moderate"]
        m_m = fact_router.Match("metric", m_any["metric_id"], m_any["similarity"]) if m_any else None
        f_m = [fact_router.Match("fact", c["fact_id"], c["similarity"], recommended=bool(c.get("recommended")))
               for c in cands]
        return m_any, m_m, f_m, fact_router.decide(policy, m_m, f_m, thresholds)

    metric_any, m_match, f_matches, route = _decide(metric_result, fact_cands)

    # "trusted pre-built knowledge first": if the raw question did NOT already hit
    # directly, translate the person's own words through the pre-built glossary (their synonym -> the
    # canonical term) and try the trusted layer once more before anything dynamic is considered. A direct
    # hit on the raw question skips this entirely -- identical behaviour and cost to before -- and the
    # raw pass's scores are merged in (best of both), so expansion can only ADD a match, never lose one.
    glossary_terms = fetch_glossary_terms(tenant_id, connection_id)
    # for the checked answer; a broad word is shown as a POSSIBLE meaning only
    broad_words = synonym_quality.broad_synonyms_for(tenant_id, glossary_terms)
    vocabulary = vocabulary_for_question(question, glossary_terms, broad=broad_words)
    expansion_names: List[str] = []
    expansion_changed_route = False
    if route.action not in ("direct_metric", "direct_fact"):
        expanded_text, expansion_names = expand_with_glossary(question, glossary_terms)
        if expansion_names:
            exp_vector, exp_tokens = _embed(config, expanded_text, api_key, model, dimensions)
            embed_tokens += exp_tokens
            metric_result = better_match_result(metric_result, check_metric_match(tenant_id, connection_id, exp_vector))
            fact_cands = merge_fact_candidates(fact_cands, fetch_fact_candidates(tenant_id, connection_id, exp_vector))
            fact_result = better_match_result(fact_result, check_fact_match(tenant_id, connection_id, exp_vector))
            before = (route.action, route.chosen.id if route.chosen else None)
            metric_any, m_match, f_matches, route = _decide(metric_result, fact_cands)
            expansion_changed_route = before != (route.action, route.chosen.id if route.chosen else None)

    embed_cost = (embed_tokens / 1_000_000) * EMBED_PRICE_PER_1M.get(model, 0)
    routing = {"policy": policy, "action": route.action, "match": route.match, "reason": route.reason,
               "candidates": [{"kind": m.kind, "id": m.id, "similarity": m.similarity}
                              for m in ([m_match] if m_match else []) + f_matches],
               "query_expansion": expansion_names, "expansion_changed_route": expansion_changed_route,
               "business_vocabulary_in_question": [v["term"] for v in vocabulary],
               "business_vocabulary": []}  # what the checked answer was given (set below when it runs)
    cost_fields = {"model": model, "embed_tokens": embed_tokens, "embed_cost_usd": round(embed_cost, 6),
                   "chat_tokens": 0, "chat_cost_usd": 0.0}

    if route.action == "direct_metric":
        routing["chosen_ids"] = [metric_any["metric_id"]]
        return {"mode": "metric_bypass", "metric": metric_any, "routing": routing, **cost_fields}
    if route.action == "direct_fact":
        # the fact the ROUTER chose, not blindly fact_cands[0] -- decide() may now prefer
        # a recommended near-tie, and the threshold it checked belongs to ITS pick.
        top = next((c for c in fact_cands if route.chosen and c["fact_id"] == route.chosen.id), fact_cands[0])
        routing["chosen_ids"] = [top["fact_id"]]
        narrated = _narrate_direct_fact(tenant_id, question, top, fact_cands, narration_mode, vocabulary)
        routing["narration_mode"] = narration_mode
        if narrated:
            routing["check_reason"] = narrated["reason"]
            routing["business_vocabulary"] = narrated.get("vocabulary") or []
            routing["match"] = "direct_narrated"  # so fact_answer_log reflects what actually happened
            return {"mode": "fact_bypass", "fact": narrated["fact"], "routing": routing,
                    **{**cost_fields, "chat_tokens": narrated["tokens"], "chat_cost_usd": round(narrated["cost"], 6)}}
        return {"mode": "fact_bypass", "fact": {**_public_fact(top), "match": "direct"}, "routing": routing, **cost_fields}

    adj_tokens, adj_cost = 0, 0.0
    if route.action == "adjudicate":
        band_ids = {m.id for m in route.candidates}
        cands = [c for c in fact_cands if c["fact_id"] in band_ids]
        if m_match and m_match.similarity >= thresholds.fact_floor:
            mc = _metric_candidate(tenant_id, metric_any)
            if mc:
                cands.append(mc)
        adj = adjudicate_fact_answer(tenant_id, question, cands, vocabulary=vocabulary)
        adj_tokens, adj_cost = adj["tokens"], adj["cost"]
        routing["business_vocabulary"] = adj.get("vocabulary") or []
        routing["check_reason"] = adj["reason"]
        if adj["accepted"]:
            cited = adj["facts"]
            routing["chosen_ids"] = [c["fact_id"] for c in cited]
            ages = [c["computed_at"] for c in cited if c.get("computed_at")]
            fact_payload = {
                "match": "adjudicated", "fact_id": cited[0]["fact_id"], "fact_text": adj["answer"],
                "answer": adj["answer"], "similarity": max(c["similarity"] for c in cited),
                "computed_at": min(ages) if ages else None,  # the OLDEST cited fact bounds the answer's freshness
                "facts": [_public_fact(c) for c in cited],
            }
            return {"mode": "fact_bypass", "fact": fact_payload, "routing": routing,
                    **{**cost_fields, "chat_tokens": adj_tokens, "chat_cost_usd": round(adj_cost, 6)}}
        route = fact_router.fallback(policy, route.candidates, f"checked answer declined: {adj['reason']}")
        routing.update(action=route.action, reason=route.reason)

    routing["fact_miss"] = route.log_fact_miss
    if route.action == "decline":
        closest = "; ".join(f"{c['fact_text'][:120]}" for c in fact_cands[:3])
        return {"mode": "declined", "routing": routing, **{**cost_fields, "chat_tokens": adj_tokens, "chat_cost_usd": round(adj_cost, 6)},
                "reason": ("This workspace answers only from verified facts, and none covers this question."
                           + (f" Closest facts: {closest}" if closest else "")
                           # a decline that doesn't say WHY or how to change it looks
                           # like the system can't answer, when it is a deliberate setting.
                           + " (Policy 'facts_only': the assistant will not query the underlying tables. An "
                             "administrator can switch this workspace to 'facts_first' so that, when no "
                             "pre-built fact covers a question, it searches the data directly.)"),
                "closest_facts": [_public_fact(c) for c in fact_cands[:3]]}

    slots_result = decompose_question(question, tenant_id)
    chat_tokens = slots_result.get("tokens", 0) + adj_tokens
    # chat_llm.call_chat() can genuinely
    # return cost=None (unrecognized provider/model pricing) -- collapsed
    # to 0.0 here rather than propagated, since this is a per-request
    # audit field, not a cumulative spend total the way the batch
    # scripts' running totals are; a $0 line for one untracked-pricing
    # request is a minor, acceptable simplification here, not a real
    # under-reporting risk the way silently zeroing a BATCH total would be.
    chat_cost = (slots_result.get("cost") or 0.0) + adj_cost

    slot_results = []
    all_glossary_matches: List[Dict[str, Any]] = []
    slot_vectors: Dict[str, List[float]] = {}   # kept for the whole-question plan
    for slot in slots_result["slots"]:
        # Re-embed each slot's own text (question-level embedding above is
        # still used for the metric check, which runs against the WHOLE
        # question, not a decomposed slot -- a metric answers the whole
        # question, not a fragment of it).
        slot_vector, slot_tokens = _embed(config, slot["text"], api_key, model, dimensions)
        embed_tokens += slot_tokens
        slot_vectors[slot["text"]] = slot_vector
        glossary_matches = match_glossary_terms(slot["text"], glossary_terms, broad=broad_words)
        all_glossary_matches.extend(glossary_matches)
        tables = score_tables(tenant_id, connection_id, slot_vector, glossary_matches)
        top_table_ids = [t["table_id"] for t in tables[:3]]
        columns = score_columns(tenant_id, connection_id, slot_vector, glossary_matches, table_ids=top_table_ids or None)
        slot_results.append({
            "slot_type": slot["slot_type"], "slot_text": slot["text"],
            "tables": tables, "columns": columns,
            # the tables this part's signed-off words point to, for the whole-question plan
            "term_tables": sorted({m["table_id"] for m in glossary_matches if m.get("table_id")}),
        })

    # a table hidden in a value or a condition that no part leads with gets a part of its own (the
    # split varies: x03 came as one part, then as two -- both on the encounters table)
    tops = {s["tables"][0]["table_id"] for s in slot_results if s["tables"]}
    if tops:
        several = len(slot_results) > 1
        try:
            extra = hidden_parts(tenant_id, connection_id, question, tops,
                                 [s["slot_text"] for s in slot_results] if several else None)
        except Exception as exc:  # noqa: BLE001 -- the question is answered as before
            logger.warning("layer3_retrieval: hidden parts not looked for: %s", exc)
            extra = []
        for h in extra:
            vec, tok = _embed(config, h["text"], api_key, model, dimensions)
            embed_tokens += tok
            slot_vectors[h["text"]] = vec
            gm = match_glossary_terms(h["text"], glossary_terms, broad=broad_words)
            all_glossary_matches.extend(gm)
            slot_results.append({
                "slot_type": "filter", "slot_text": h["text"], "hidden_because": h["why"],
                "tables": score_tables(tenant_id, connection_id, vec, gm),
                "columns": score_columns(tenant_id, connection_id, vec, gm, table_ids=[h["table_id"]]),
                "term_tables": [h["table_id"]],
            })
        if extra:
            hid = {h["table_id"] for h in extra}
            n = len(slot_results) - len(extra)
            slot_results[:n] = [leave_to_hidden_parts(s, hid) for s in slot_results[:n]]
            slots_result = {**slots_result, "is_multi_table": True}

    embed_cost = (embed_tokens / 1_000_000) * EMBED_PRICE_PER_1M.get(model, 0)  # recomputed: now includes every slot embed
    _ids = list({m["table_id"] for m in all_glossary_matches if m.get("table_id")})
    _names = {r["table_id"]: r["table_name"] for r in database.fetch_all(
        "SELECT table_id, table_name FROM table_metadata WHERE table_id = ANY(:ids)", {"ids": _ids})} if _ids else {}
    base_result = {
        "glossary_context": build_glossary_context(all_glossary_matches, _names),
        "embed_tokens": embed_tokens, "embed_cost_usd": round(embed_cost, 6),
        "chat_tokens": chat_tokens, "chat_cost_usd": round(chat_cost, 6),
        "metric_context": metric_result["moderate"],  # may be None
        "fact_context": fact_result["moderate"],  # may be None
        "model": model,
        "routing": routing,  # why this went to SQL (logged to fact_answer_log)
    }

    if not slots_result["is_multi_table"]:
        # Single-table: hard pre-select top-1 -- deterministic, no
        # candidate list exposed downstream.
        slot = slot_results[0]
        top_table = slot["tables"][0] if slot["tables"] else None
        # real gap found on the first live run -- this
        # used to return top_table unconditionally, however weak its
        # actual similarity, with nothing in the response signaling a
        # weak match. Floor applies to raw similarity, not the composite
        # score -- a low-relevance table with high trust_score must not
        # be able to pass on trust alone.
        if top_table is None or top_table["similarity"] < NO_MATCH_SIMILARITY:
            return {
                "mode": "no_confident_match",
                "best_candidate": top_table,  # surfaced for transparency/debugging, NOT presented as an answer
                **base_result,
            }
        columns = slot["columns"]
        try:            # a chosen reading decides; two close readings ask back
            r = single_reading(tenant_id, connection_id, slot, slot_vectors[slot["slot_text"]], all_glossary_matches)
        except Exception as exc:  # noqa: BLE001 -- the question is answered as before
            logger.warning("layer3_retrieval: the reading check failed, answering as before: %s", exc)
            r = None
        if r and r.get("mode") == "ask_back":
            return {**r, **base_result}
        if r:
            top_table, columns = r["table"], r["columns"]
        return {
            "mode": "single_table",
            "table": top_table,
            "columns": columns,
            **base_result,
        }

    # Multi-table: expose real scored candidates per slot, plus join
    # confidence between each slot's LEADING candidate table -- a
    # deliberate tradeoff: more predictable pre-selection vs.
    # letting Layer 4/the LLM reason about genuinely close calls. Not the
    # only valid choice.
    # unlike single_table, this doesn't block on a low
    # score -- multi_table already exposes full candidate lists for a
    # future Layer 4 to reason about, so a hard floor here would throw
    # away exactly the transparency this mode exists to provide. Each
    # slot gets a soft low_confidence flag instead.
    # (M2): one plan for the whole question -- each part's table chosen from column evidence,
    # the fewest tables joined; every part on one table makes it a one-table answer. A planning failure keeps the
    # former choice (logged), never stops the answer.
    try:
        planned = plan_slots(tenant_id, connection_id, slot_results, slot_vectors, all_glossary_matches)
    except Exception as exc:  # noqa: BLE001 -- the parts keep their own top tables, as before
        logger.warning("layer3_retrieval: the whole-question plan failed, keeping each part's own table: %s", exc)
        planned = {"mode": "multi_table", "slots": slot_results, "plan": None}
    if planned["mode"] == "single_table":
        return {"mode": "single_table", "table": planned["table"], "columns": planned["columns"],
                "plan": planned["plan"], **base_result}
    if planned["mode"] == "ask_back":
        return {**planned, **base_result}
    slot_results = planned["slots"]
    base_result["plan"] = planned["plan"]

    for s in slot_results:
        top = s["tables"][0] if s["tables"] else None
        s["low_confidence"] = top is None or top["similarity"] < NO_MATCH_SIMILARITY

    leading_tables = [s["tables"][0]["table_id"] for s in slot_results if s["tables"]]
    join_paths = []
    for i in range(len(leading_tables)):
        for j in range(i + 1, len(leading_tables)):
            a, b = leading_tables[i], leading_tables[j]
            if a == b:
                continue
            jc = join_confidence(tenant_id, a, b)
            if jc["status"] != "none":
                jc["distinct_count_source"] = _cardinality_sanity_check(a, jc.get("source_column")) \
                    if jc.get("source_column") else None
                jc["distinct_count_target"] = _cardinality_sanity_check(b, jc.get("target_column")) \
                    if jc.get("target_column") else None
            join_paths.append({"table_a": a, "table_b": b, **jc})

    return {
        "mode": "multi_table",
        "slots": slot_results,
        "join_paths": join_paths,
        **base_result,
    }


# ---------------------------------------------------------------------------
# CLI -- convention, missed in the original build
# (real gap: every other CRUD/pipeline module in this project has one,
# this one didn't). Prints retrieve()'s full structured output as JSON.
# ---------------------------------------------------------------------------
import argparse
import sys


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Governed Context Layer 3 retrieval for one question.")
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--connection-id", default=None, help="Omit to search every ACTIVE connection under the tenant (DECISIONS.md #180).")
    parser.add_argument("--question", required=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    result = retrieve(args.tenant_id, args.connection_id, args.question)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result.get("mode") != "declined" else 1


if __name__ == "__main__":
    sys.exit(main())
