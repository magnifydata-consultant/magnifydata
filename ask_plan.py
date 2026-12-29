"""
ask_plan.py -- (build M2): Ask chooses the tables for the WHOLE question at once.

Before, each part of a question (the measure, what it is broken down by, a filter) took its own best-ranked table, and
those were joined by the shortest path -- so "total claim cost by payer" could take a table WITHOUT the cost and join
four tables through a chasm, while one table held both. Now:

  * every part has candidate tables -- its own top tables by their descriptions (Layer 3) -- each with a FIT: how
    well its best column Ask may use matches the part (column evidence -- J1). A column on a table the part did not
    rank never pulls that table in (a stored counter named "encounters", a payer-ID column: both answered wrongly);
  * a table's fit is the better of its best column's match and the table's own match (a count of encounters is about
    the encounters TABLE, not a column named "encounters"); it covers a part only when it fits nearly as well
    (COVER_MARGIN) as the best table for that part -- so a weak column never stands in for the right table;
  * a plan assigns every part one candidate table; it is scored as the sum of the parts' fits, less a cost for every
    further table it needs (each table joined, and each table needed in between), and a little more for a join on a
    merely suggested relationship (a confirmed one is trusted). The best plan wins; ties go to fewer tables, then to
    the parts' own first candidates (deterministic). A part is covered only by a table whose column fits at least
    MIN_FIT; no covering plan -> no plan (Layer 3 keeps its former choice, and Layer 5 declines as before);
  * the tables in between are found over the relationships Ask may use (never many-to-many), greedily, shortest first,
    at most MAX_JOIN_TABLES in all -- the Steiner-tree approximation join planners use.

A plan whose parts all chose ONE table makes the question a one-table answer: nothing to join, nothing to multiply.
Pure apart from `join_graph` / `load_graphs` (which read the relationships); no model call, no cost.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Tuple

import database

MAX_JOIN_TABLES = 6        # (A1): the question's tables plus the ones in between, at most
TABLE_COST = 0.06          # each further table a plan needs
SUGGESTED_COST = 0.02      # on top, for each join on a relationship no person has confirmed
MIN_FIT = 0.25             # a part is covered by a table only when it fits at least this well
COVER_MARGIN = 0.05        # ... AND nearly as well as the best table for that part
MAX_PER_PART = 4           # candidate tables per part: its own top tables (Layer 3 ranks them by their descriptions)
MAX_PLANS = 3000           # plans considered at most (fewer candidates per part beyond that)

Edge = Tuple[str, str, str, bool]        # (other table, my column, its column, confirmed)


def _many_to_many(card: Optional[str]) -> bool:
    return (card or "").upper().replace(" ", "") in ("N:M", "M:N", "N:N", "M:M")


def join_graph(tenant_id: str, connection_id: str, allow_suggested: bool) -> Dict[str, List[Edge]]:
    """The relationships Ask may join on, among one connection's active tables: confirmed ones, suggested ones too
    when allowed; never rejected (inactive) or many-to-many ones (totals would count rows twice)."""
    edges = database.fetch_all(
        "SELECT r.source_table_id, r.source_column, r.target_table_id, r.target_column, r.is_reviewed, "
        "COALESCE(r.measured_cardinality, r.cardinality) AS card FROM table_relationship_metadata r "
        "JOIN table_metadata s ON s.table_id = r.source_table_id AND s.active_flag = TRUE "
        "JOIN table_metadata g ON g.table_id = r.target_table_id AND g.active_flag = TRUE "
        "WHERE r.tenant_id = :t AND r.active_flag = TRUE AND s.connection_id = :c AND g.connection_id = :c",
        {"t": tenant_id, "c": connection_id})
    graph: Dict[str, List[Edge]] = {}
    for e in edges:
        confirmed = bool(e["is_reviewed"])
        if not (confirmed or allow_suggested) or _many_to_many(e["card"]):
            continue
        graph.setdefault(e["source_table_id"], []).append(
            (e["target_table_id"], e["source_column"], e["target_column"], confirmed))
        graph.setdefault(e["target_table_id"], []).append(
            (e["source_table_id"], e["target_column"], e["source_column"], confirmed))
    return graph


def connect(graph: Dict[str, List[Edge]], table_ids: List[str]) -> Tuple[Dict[str, set], Optional[str], int]:
    """Join the tables, in order, each to those before it by the shortest path (breadth first). Returns
    ({table in between: {its join columns}}, reason, joins on suggested relationships). reason: None when joined (or
    one table), "no_path" when some table cannot be reached, "too_many" past MAX_JOIN_TABLES."""
    chosen = list(dict.fromkeys(t for t in table_ids if t))
    if len(chosen) < 2:
        return {}, None, 0
    tree, bridges, suggested = {chosen[0]}, {}, 0
    for goal in chosen[1:]:
        if goal in tree:
            continue
        prev: Dict[str, Any] = {t: None for t in tree}
        # a fixed order (a set's order differs between runs): the question's tables first, then those in between
        frontier, found = [t for t in chosen if t in tree] + sorted(tree - set(chosen)), None
        while frontier and found is None:
            nxt = []
            for node in frontier:
                for other, my_col, other_col, confirmed in graph.get(node, []):
                    if other not in prev:
                        prev[other] = (node, my_col, other_col, confirmed)
                        if other == goal:
                            found = other
                            break
                        nxt.append(other)
                if found:
                    break
            frontier = nxt
        if found is None:
            return {}, "no_path", 0
        node = found
        while prev[node] is not None:
            parent, parent_col, node_col, confirmed = prev[node]
            suggested += 0 if confirmed else 1
            for t, col in ((parent, parent_col), (node, node_col)):
                if t not in chosen:
                    bridges.setdefault(t, set()).add(col)
            tree.add(node)
            node = parent
        if len(tree | set(chosen)) > MAX_JOIN_TABLES:
            return {}, "too_many", 0
    return bridges, None, suggested


def load_graphs(tenant_id: str, table_ids: List[str]) -> Tuple[Dict[str, str], Dict[str, Dict[str, List[Edge]]]]:
    """Each table's connection, and each connection's join graph (by the workspace's join setting)."""
    import layer4_assembly           # local: layer4_assembly imports this module
    ids = list(dict.fromkeys(table_ids))
    conn_of = {r["table_id"]: r["connection_id"] for r in database.fetch_all(
        "SELECT table_id, connection_id FROM table_metadata WHERE table_id = ANY(:i)", {"i": ids})} if ids else {}
    allow = layer4_assembly.ask_join_policy(tenant_id) == "confirmed_and_suggested"
    return conn_of, {c: join_graph(tenant_id, c, allow) for c in sorted(set(conn_of.values()))}


def plan(fits: List[Dict[str, float]], conn_of: Dict[str, str],
         graphs: Dict[str, Dict[str, List[Edge]]]) -> Optional[Dict[str, Any]]:
    """The best plan for the whole question, or None when no plan covers every part.

    fits: per part, {table_id: fit} in the part's own order of preference (its first candidate first).
    Returns {"tables": [the table of each part], "bridges": {table in between: {join columns}}, "score": ...,
    "single": the one table when every part chose the same table, else None, "options": plans considered}."""
    options: List[List[Tuple[str, float, int]]] = []
    for f in fits:
        # a table covers the part only when it fits nearly as well as the best table for it: a weak column (an id
        # where a name is asked for) on the measure's table must not "cover" a breakdown that lives elsewhere --
        # found on Synthea's Raw tables, where that turned "cost by payer" into "cost by payer id"
        top = max([float(v) for v in f.values() if v is not None] or [0.0])
        ranked = [(t, float(v), i) for i, (t, v) in enumerate(f.items())
                  if v is not None and float(v) >= MIN_FIT and float(v) >= top - COVER_MARGIN]
        ranked.sort(key=lambda x: (-x[1], x[2]))
        if not ranked:
            return None
        options.append(ranked)
    per_part = MAX_PER_PART
    while per_part > 1 and _product([min(len(o), per_part) for o in options]) > MAX_PLANS:
        per_part -= 1
    options = [o[:per_part] for o in options]

    best, best_key, considered, cache = None, None, 0, {}
    per_set: Dict[frozenset, Tuple[Any, Dict[str, Any]]] = {}   # the best plan per set of tables
    for combo in itertools.product(*options):
        considered += 1
        tables = [c[0] for c in combo]
        distinct = list(dict.fromkeys(tables))
        conns = {conn_of.get(t) for t in distinct}
        if len(distinct) > 1 and (len(conns) != 1 or None in conns):
            continue                                      # one query reads one database
        key = tuple(distinct)
        if key not in cache:
            cache[key] = connect(graphs.get(next(iter(conns)), {}), distinct) if len(distinct) > 1 else ({}, None, 0)
        bridges, reason, suggested = cache[key]
        if reason:
            continue
        n_tables = len(distinct) + len(bridges)
        score = sum(c[1] for c in combo) - TABLE_COST * (n_tables - 1) - SUGGESTED_COST * suggested
        rank = (-round(score, 9), n_tables, sum(c[2] for c in combo))
        cand = {"tables": tables, "bridges": {k: set(v) for k, v in bridges.items()}, "score": round(score, 4),
                "single": distinct[0] if len(distinct) == 1 else None}
        s = frozenset(distinct)
        if s not in per_set or rank < per_set[s][0]:
            per_set[s] = (rank, cand)
        if best_key is None or rank < best_key:
            best_key, best = rank, cand
    if best is not None:
        best["options"] = considered
        # the best plan reading a DIFFERENT set of tables -- when it is nearly as good, the question reads two ways
        others = sorted((v for k, v in per_set.items() if k != frozenset(best["tables"])), key=lambda x: x[0])
        best["runner_up"] = {"tables": others[0][1]["tables"], "score": others[0][1]["score"]} if others else None
    return best


def _product(xs: List[int]) -> int:
    out = 1
    for x in xs:
        out *= x
    return out
