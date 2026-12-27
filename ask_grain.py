"""(M3, J3) -- no total a join would multiply.

A join to the "many" side of a relationship repeats the rows of the table it starts from: summing encounters' cost over
`patients JOIN encounters JOIN medications` counts each encounter once per medication of its patient (a chasm trap);
summing a payer's figure over `payers JOIN encounters` counts it once per encounter (a fan trap). For each SELECT in a
query that already passed `explorer_validators.validate_join_sql`:

- each join between two TABLES follows a relationship, which says which side is "many" (the column that points) and
  which is "one" (the key it points at); 1:1 is safe both ways; a join to a WITH part or subquery is treated as a step
  to a "one" side (such a part is normally one row per key -- the way to write these questions);
- SUM / AVG / COUNT(column) / any other aggregate over a table's columns is safe only when every join leaving that
  table, across the whole SELECT, goes many-to-one; COUNT(*) when one table reaches every other that way;
  COUNT(DISTINCT ...), MIN and MAX are never changed by repeated rows.

Refused queries raise SqlValidationError with "more than once" and how to write it instead (each measure summed in
its own WITH part, then joined) -- Layer 5 gives it to the one repair; a repair that still multiplies is
declined in plain words. Open edition (Ask is open)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlglot import exp

from explorer_validators import SqlValidationError

Side = Tuple[str, str]                    # (table name, column), lower case
HOW = ("sum each measure in its own WITH part (grouped by the column it is joined on, e.g. the patient), then join "
       "those results")
_SAFE_AGGS = (exp.Min, exp.Max)


def _ups(edges: Iterable[Tuple[Side, Side, Optional[str]]]) -> Dict[frozenset, set]:
    """{the relationship's two sides: the set of (from table, to table) steps that go many-to-one (or 1:1)}."""
    out: Dict[frozenset, set] = {}
    for src, tgt, card in edges:
        s, t = (src[0].lower(), src[1].lower()), (tgt[0].lower(), tgt[1].lower())
        c = (card or "N:1").upper().replace(" ", "")
        if c in ("1:1", "ONE-TO-ONE"):
            steps = {(s[0], t[0]), (t[0], s[0])}
        elif c in ("1:N", "ONE-TO-MANY"):
            steps = {(t[0], s[0])}            # the target side holds the pointing column
        else:                                 # N:1 and unknown: the source column points at the target key
            steps = {(s[0], t[0])}
        out[frozenset((s, t))] = steps
    return out


def _own(node: exp.Expression, sel: exp.Select) -> bool:
    """True when `node` belongs to `sel` itself, not to a SELECT nested inside it."""
    return node.find_ancestor(exp.Select) is sel


def _scope(sel: exp.Select, aliases: Dict[str, Optional[str]]) -> Dict[str, str]:
    """{alias in this SELECT: a node name} -- a table's name, or 'derived:<alias>' for a WITH part / subquery."""
    nodes: Dict[str, str] = {}
    froms = [sel.args.get("from_") or sel.args.get("from")] + list(sel.args.get("joins") or [])   # sqlglot 30: from_
    for f in froms:
        if f is None:
            continue
        this = f.this if isinstance(f, (exp.From, exp.Join)) else f
        if isinstance(this, exp.Table):
            key = (this.alias_or_name or this.name or "").lower()
            real = aliases.get(key)
            nodes[key] = real if real else f"derived:{key}"
        elif isinstance(this, exp.Subquery) and this.alias:
            nodes[this.alias.lower()] = f"derived:{this.alias.lower()}"
    return nodes


def _steps(sel: exp.Select, nodes: Dict[str, str], ups: Dict[frozenset, set]) -> List[Tuple[str, str, bool]]:
    """Every join of this SELECT as (node, node, safe from the first to the second) -- both directions listed."""
    out: List[Tuple[str, str, bool]] = []
    for j in sel.args.get("joins") or []:
        on = j.args.get("on")
        if on is None:
            continue
        for cond in (list(on.flatten()) if isinstance(on, exp.And) else [on]):
            if not (isinstance(cond, exp.EQ) and isinstance(cond.this, exp.Column)
                    and isinstance(cond.expression, exp.Column)):
                continue
            a_alias, b_alias = (cond.this.table or "").lower(), (cond.expression.table or "").lower()
            if a_alias not in nodes or b_alias not in nodes:
                continue
            a, b = nodes[a_alias], nodes[b_alias]
            if a == b:
                continue
            if a.startswith("derived:") or b.startswith("derived:"):
                out.append((a, b, b.startswith("derived:")))      # into a WITH part / subquery: a "one" side
                out.append((b, a, a.startswith("derived:")))
                continue
            key = frozenset(((a, cond.this.name.lower()), (b, cond.expression.name.lower())))
            safe = ups.get(key, set())
            out.append((a, b, (a, b) in safe))
            out.append((b, a, (b, a) in safe))
    return out


def _repeated(start: str, steps: List[Tuple[str, str, bool]]) -> Optional[str]:
    """The table whose join repeats `start`'s rows, or None when every join leaving it goes many-to-one."""
    seen, frontier = {start}, [start]
    while frontier:
        u = frontier.pop()
        for a, b, safe in steps:
            if a != u or b in seen:
                continue
            if not safe:
                return b
            seen.add(b)
            frontier.append(b)
    return None


def _label(node: str) -> str:
    return node.split(":", 1)[1] if node.startswith("derived:") else node


def check(sql_ast: exp.Select, aliases: Dict[str, Optional[str]],
          edges: Iterable[Tuple[Side, Side, Optional[str]]]) -> None:
    """Raise SqlValidationError when a total in the query would count rows more than once (see the module text).
    `aliases`: validate_join_sql's map; `edges`: (source side, target side, cardinality) of each relationship."""
    ups = _ups(edges)
    for sel in sql_ast.find_all(exp.Select):
        if not sel.args.get("joins"):
            continue
        nodes = _scope(sel, aliases)
        steps = _steps(sel, nodes, ups)
        if not steps:
            continue
        for agg in sel.find_all(exp.AggFunc):
            if not _own(agg, sel) or isinstance(agg, _SAFE_AGGS):
                continue
            if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct):
                continue
            cols = [c for c in agg.find_all(exp.Column) if c.table]
            if isinstance(agg, exp.Count) and (isinstance(agg.this, exp.Star) or not cols):
                real = sorted({n for n in nodes.values() if not n.startswith("derived:")})
                if real and not any(_repeated(n, steps) is None for n in real):
                    raise SqlValidationError(
                        "A row count in this query would count rows more than once: the tables it joins each have "
                        "several rows for what they are joined on, so every row is repeated. Count one table's rows "
                        f"with COUNT(DISTINCT its id), or {HOW}.")
                continue
            for t in sorted({nodes.get((c.table or "").lower(), "") for c in cols}):
                if not t or t.startswith("derived:"):
                    continue
                other = _repeated(t, steps)
                if other is not None:
                    raise SqlValidationError(
                        f"A total in this query would count rows more than once: each row of {t} is repeated for "
                        f"every matching row of {_label(other)} once they are joined, so the total comes out too "
                        f"large. Instead, {HOW}.")
