"""
ask_labels.py: an answer broken down by a CODE shows the NAME the code stands for.

Measured on Synthea: "total claim cost by payer" was grouped by encounters.payer -- the payer's id -- and
the answer read as ids: 5 of the 9 wrong answers had the right numbers and no names. Asking the model harder would
still leave it to the model; this is done by code, after the query ran:

1. each answer column that is a real table's column, unchanged (also through WITH parts and subqueries), is traced
   to that column;
2. if it is the pointing side of a relationship Ask may use (setting) -- encounters.payer -> payers.id -- and
   the table pointed to has a name column (name, title, label, ..._name, description) Ask may read for this person,
   the names are read with ONE small query on that table, for the codes in the answer only, and masked like any value;
3. the code is replaced by its name; when two codes in the answer share a name, both are shown ("Aetna (d1-8e)") so
   two payers never read as one; a code with no name, a masked name, a computed column keep the code.

Rows, their order and every total are unchanged. Never raises: any problem leaves the answer as it was (logged).
Open edition (Ask is open).
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from sqlglot import exp

import database
import security

logger = logging.getLogger("byod.ask_labels")

NAME_COLUMNS = ("name", "display_name", "full_name", "title", "label", "description")
_TEXT = re.compile(r"char|text|string|varchar|nvarchar|clob", re.I)


# ---------------------------------------------------------------------------
# 1. which answer columns are a real table's column, unchanged
# ---------------------------------------------------------------------------
def _from_items(sel: exp.Select) -> List[exp.Expression]:
    f = sel.args.get("from_") or sel.args.get("from")
    items = [f.this] if f is not None else []
    return items + [j.this for j in (sel.args.get("joins") or [])]


def _trace(sel: exp.Expression, name: str, ctes: Dict[str, exp.Expression], depth: int = 0) -> List[Tuple[str, str]]:
    """The (real table name, column) pairs the output column `name` of `sel` is, unchanged -- one, or several for
    COALESCE(a.x, b.x) (codes merged from two parts) -- or when it is computed."""
    if depth > 8:
        return []
    if isinstance(sel, exp.Union):
        # branches stacked with UNION ALL -- the column is a code only if it is in every branch
        hits = []
        for branch in (sel.this, sel.expression):
            found = _trace(branch, name, ctes, depth + 1)
            if not found:
                return []
            hits += found
        return hits
    if not isinstance(sel, exp.Select):
        return []
    proj = next((p for p in sel.expressions if (p.alias_or_name or "").lower() == name.lower()), None)
    if proj is None:
        return []
    expr = proj.this if isinstance(proj, exp.Alias) else proj
    parts = [expr.this, *expr.expressions] if isinstance(expr, exp.Coalesce) else [expr]
    hits: List[Tuple[str, str]] = []
    for col in parts:
        found = _trace_column(sel, col, ctes, depth)
        if not found:
            return []
        hits += found
    return hits


def _trace_column(sel: exp.Select, col: exp.Expression, ctes: Dict[str, exp.Expression],
                  depth: int) -> List[Tuple[str, str]]:
    if not isinstance(col, exp.Column) or isinstance(col.this, exp.Star):
        return []
    sources: Dict[str, exp.Expression] = {}
    for it in _from_items(sel):
        sources[(it.alias_or_name or "").lower()] = it
    if col.table:
        src = sources.get(col.table.lower())
    else:
        src = next(iter(sources.values())) if len(sources) == 1 else None
    if src is None:
        return []
    if isinstance(src, exp.Subquery):
        return _trace(src.this, col.name, ctes, depth + 1)
    if isinstance(src, exp.Table):
        cte = ctes.get(src.name.lower())
        if cte is not None:
            return _trace(cte, col.name, ctes, depth + 1)
        return [(src.name, col.name)]
    return []


def code_columns(sql_ast: exp.Expression, columns: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    """{answer column: [(real table name, column), ...]} for the answer columns that are a real table's column
    unchanged (several for a COALESCE of such columns)."""
    ctes = {c.alias_or_name.lower(): c.this for c in sql_ast.find_all(exp.CTE)}
    sel = sql_ast if isinstance(sql_ast, exp.Select) else None
    if sel is None:
        return {}
    out = {}
    for c in columns:
        hit = _trace(sel, c, ctes)
        if hit:
            out[c] = hit
    return out


# ---------------------------------------------------------------------------
# 2. the relationship and the name column
# ---------------------------------------------------------------------------
def _pointed_to(tenant_id: str, table_id: str, column: str) -> Optional[Dict[str, Any]]:
    """The table and key this column points to, on a relationship Ask may join on (setting)."""
    import layer4_assembly
    allow_suggested = layer4_assembly.ask_join_policy(tenant_id) == "confirmed_and_suggested"
    for r in database.fetch_all(
            "SELECT source_table_id, source_column, target_table_id, target_column, is_reviewed, "
            "COALESCE(measured_cardinality, cardinality) AS card FROM table_relationship_metadata "
            "WHERE tenant_id = :t AND active_flag = TRUE AND ((source_table_id = :s AND lower(source_column) = "
            "lower(:c)) OR (target_table_id = :s AND lower(target_column) = lower(:c))) "
            "ORDER BY is_reviewed DESC, confidence_score DESC NULLS LAST",
            {"t": tenant_id, "s": table_id, "c": column}):
        if not (r["is_reviewed"] or allow_suggested):
            continue
        card = (r["card"] or "N:1").upper().replace(" ", "")
        if r["source_table_id"] == table_id and r["source_column"].lower() == column.lower() and \
                card not in ("1:N", "ONE-TO-MANY", "N:N", "M:N", "MANY-TO-MANY"):
            other, key = r["target_table_id"], r["target_column"]
        elif r["target_table_id"] == table_id and r["target_column"].lower() == column.lower() and \
                card in ("1:N", "ONE-TO-MANY"):
            other, key = r["source_table_id"], r["source_column"]
        else:
            continue
        if other != table_id:
            return {"table_id": other, "key": key}
    return None


def _name_column(tenant_id: str, table_id: str, key: str, role: str) -> Optional[str]:
    """The table's name column Ask may read for this person -- or None."""
    if not database.fetch_one("SELECT 1 FROM governed_context_table WHERE table_id = :t AND ai_eligible = TRUE",
                              {"t": table_id}):
        return None
    cols = database.fetch_all(
        "SELECT cm.column_name, cm.data_type FROM column_metadata cm JOIN governed_context_column gc ON "
        "gc.table_id = cm.table_id AND gc.column_name = cm.column_name AND gc.ai_eligible = TRUE "
        "WHERE cm.table_id = :t", {"t": table_id})
    text_cols = {c["column_name"].lower(): c["column_name"] for c in cols
                 if c["column_name"].lower() != key.lower() and _TEXT.search(c["data_type"] or "")}
    pick = next((text_cols[n] for n in NAME_COLUMNS if n in text_cols), None) or \
        next((v for k, v in sorted(text_cols.items()) if k.endswith("_name")), None)
    if not pick:
        return None
    import classified_access
    if pick not in classified_access.cleared_columns(table_id) and \
            not security.is_column_visible(role, table_id, pick, tenant_id=tenant_id):
        return None
    return pick


# ---------------------------------------------------------------------------
# 3. read the names, put them in
# ---------------------------------------------------------------------------
def apply(tenant_id: str, role: str, sql_ast: exp.Expression, columns: List[str], raw_rows: List[Dict[str, Any]],
          shown_rows: List[Dict[str, Any]], table_ids_by_name: Dict[str, str], dialect: str,
          run_sql) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """(raw rows, shown rows, note) with names in place of codes where a name is known; unchanged otherwise.
    `run_sql(table_id, sql) -> {"rows": [...]}` runs a read on one table (Layer 5's own execute)."""
    try:
        return _apply(tenant_id, role, sql_ast, columns, raw_rows, shown_rows, table_ids_by_name, dialect, run_sql)
    except Exception as exc:  # noqa: BLE001 -- names are a courtesy; the answer stands without them
        logger.warning("ask_labels #681: names not looked up (%s)", exc)
        return raw_rows, shown_rows, None


def _apply(tenant_id, role, sql_ast, columns, raw_rows, shown_rows, table_ids_by_name, dialect, run_sql):
    if not raw_rows:
        return raw_rows, shown_rows, None
    by_name = {k.lower(): v for k, v in table_ids_by_name.items()}
    named = []
    raw = [dict(r) for r in raw_rows]
    shown = [dict(r) for r in shown_rows]
    for out_col, hits in code_columns(sql_ast, columns).items():
        targets = []
        for tname, col in hits:
            tid = by_name.get(tname.lower())
            targets.append(_pointed_to(tenant_id, tid, col) if tid else None)
        # every part must be a code for the SAME table and key (COALESCE(a.payer, b.payer))
        if not targets or None in targets or any((t["table_id"], t["key"].lower()) !=
                                                 (targets[0]["table_id"], targets[0]["key"].lower()) for t in targets):
            continue
        target = targets[0]
        label = _name_column(tenant_id, target["table_id"], target["key"], role)
        if not label:
            continue
        # only codes the person sees unmasked, and that can be written as a plain literal
        codes = []
        for r_raw, r_shown in zip(raw, shown):
            v = r_raw.get(out_col)
            if v is None or r_shown.get(out_col) != v or (isinstance(v, str) and ":" in v):
                continue
            if v not in codes:
                codes.append(v)
        if not codes:
            continue
        trow = database.fetch_one("SELECT table_name FROM table_metadata WHERE table_id = :t", {"t": target["table_id"]})
        lits = [exp.Literal.number(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                else exp.Literal.string(str(v)) for v in codes]
        q = exp.select(exp.column(target["key"]), exp.column(label)).from_(exp.to_table(trow["table_name"])) \
            .where(exp.In(this=exp.column(target["key"]), expressions=lits))
        found = run_sql(target["table_id"], q.sql(dialect=dialect or "postgres"))["rows"]
        import classified_access
        found = security.mask_rows(found, target["table_id"], role, tenant_id=tenant_id,
                                   also_visible=classified_access.cleared_columns(target["table_id"]))
        names: Dict[str, Any] = {}
        for f in found:
            k = next((f[c] for c in f if c.lower() == target["key"].lower()), None)
            n = next((f[c] for c in f if c.lower() == label.lower()), None)
            if k is None or n is None or (isinstance(n, str) and n.startswith("[REDACTED")):
                continue
            names[str(k)] = n
        if not names:
            continue
        shared = {n for n in names.values() if list(names.values()).count(n) > 1}
        for rows in (raw, shown):
            for r in rows:
                v = r.get(out_col)
                n = names.get(str(v)) if v is not None else None
                if n is not None:
                    r[out_col] = f"{n} ({v})" if n in shared else n
        named.append((out_col, trow["table_name"]))
    if not named:
        return raw_rows, shown_rows, None
    note = "Showed names in place of codes: " + "; ".join(f"'{c}' with the names from {t}" for c, t in named) + "."
    return raw, shown, note
