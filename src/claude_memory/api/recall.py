"""Shared recall + embed-on-write helpers for the Postgres entry points.

Both recall entry points in ``api/app.py`` — the REST ``recall_memories`` and the
FastMCP ``memory_recall`` tool — retrieve through the single :func:`_fused_recall`
helper here, and both store paths (REST ``store_memory`` + FastMCP ``memory_store``)
schedule embed-on-write through :func:`schedule_embedding`. Factoring the retrieval
and write-side embedding into one place each is the anti-drift guarantee of S8: the
two near-identical SQL bodies that previously lived inline can no longer diverge.

Degrade contract (challenger must_fix #3, ADR-0002/0004)
--------------------------------------------------------
When BOTH ``MEMORY_EMBEDDINGS_ENABLED`` and ``MEMORY_GRAPH_ENABLED`` are off (the
default, and the SQLite-only / pre-pgvector posture), :func:`_fused_recall` is a
**true no-op**: it runs the EXACT current ``ts_rank`` lexical SQL (the additive
``ts_rank*0.7 + importance*0.3`` blend, the ``plainto_tsquery`` AND-match, and the
relevance-bounded OR-broaden fallback) and returns the rows verbatim. It is NOT an
RRF collapse — RRF-rank × multiplicative-importance reorders relative to the additive
blend, so collapsing to a single-leg RRF would silently change default-sort ordering
and break the existing recall tests. Fusion engages only when ≥1 leg flag is on, and
that ordering change is acknowledged as flag-gated, never sold as a no-op.

Privacy (ADR-0003)
------------------
Sensitive rows are never embedded (:func:`schedule_embedding` refuses them) and never
appear in the dense leg (the dense CTE filters ``embedding IS NOT NULL`` and sensitive
rows keep a NULL embedding). The embedding column lives ONLY in Postgres — ``sync.py``
is untouched and the SQLite cache stays purely lexical.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

import asyncpg  # type: ignore[import-untyped]

from claude_memory.api import metrics
from claude_memory.api.visibility import readable_ids, viewer_for, visible_clause
from claude_memory.embeddings import Embedder, select_embedder

logger = logging.getLogger(__name__)

#: Strong references to in-flight embed-on-write tasks. ``asyncio.create_task`` only holds
#: a weak reference, so without this a fire-and-forget embed task could be garbage-collected
#: mid-flight; we keep the task here and drop it in the done-callback.
_background_tasks: "set[asyncio.Task[None]]" = set()

# ── Feature flags ────────────────────────────────────────────────────────────
#: Gates the dense (semantic) recall leg and embed-on-write. Default OFF.
EMBEDDINGS_FLAG_ENV = "MEMORY_EMBEDDINGS_ENABLED"
#: Gates the concept-graph recall leg (phase-2). Default OFF.
GRAPH_FLAG_ENV = "MEMORY_GRAPH_ENABLED"

# ── Fusion / lexical constants ───────────────────────────────────────────────
#: RRF constant (Cormack/Clarke/Buettcher 2009); 60 is the canonical default and
#: matches the offline harness (``benchmarks/retrievers/hybrid.py``).
_RRF_K = 60

#: Per-leg RRF weights. Lexical + dense each get full weight; the graph leg's weight is
#: swept offline (the production graph leg lands in a later slice).
_W_LEX = 1.0
_W_DENSE = 1.0

#: How many candidates the dense ANN leg pulls before fusion (mirrors the offline depth).
_DENSE_LIMIT = 50

#: A query of at least this many words skips the OR-broaden when the AND-match and the
#: dense leg already fill the limit. Judged on 140 real queries from the week to
#: 2026-12-30: for agent searches (all 15 words or fewer) the OR rows carry real keyword
#: matches and skipping them cost nDCG@10 (0.809 -> 0.707 at 4-7 words); for 20-150 word
#: prompts they are noise and skipping them raised nDCG@10 from 0.533 to 0.640.
_OR_SKIP_MIN_WORDS = 20

#: How long a long query's OR-broaden waits for the dense leg before starting anyway.
#: A warm embed takes 26 ms p50 and 32 ms p95 for a 20-150 word prompt, and the HNSW
#: search 5-30 ms, so a healthy dense leg is back well inside it. The hedge bounds how
#: long a dense leg that hangs rather than fails can hold an outage's broaden back.
_OR_HEDGE_S = 0.1

#: OR-broadening fallback: when the precise AND-match is sparse we widen to an OR-match
#: to fill results, but only with rows whose relevance (ts_rank) clears this floor. Below
#: it a row merely contains one query word incidentally — noise. Shared by both entry
#: points so the lexical behaviour cannot drift between them.
#:
#: Applied in Python, AFTER the query's ``ORDER BY rank DESC ... LIMIT``, which is exactly
#: equivalent to filtering in SQL: when at least ``limit`` rows clear the floor the top
#: ``limit`` by rank all clear it, and when fewer do the Python filter drops precisely the
#: rows the WHERE predicate would have. As a WHERE predicate it made Postgres evaluate
#: ts_rank twice for every candidate row, once to filter and once to sort.
OR_BROADEN_MIN_RANK = 0.01

# ── Link semantics (ADR-0007) ────────────────────────────────────────────────
#: Max hops when walking a supersedes chain — shared by the recall redirect walk
#: here and the link-create cycle check in ``api/app.py`` so the two bounds
#: cannot drift.
SUPERSEDES_DEPTH_CAP = 10

#: Cap on resolved-by auto-attachments per recall response. Attachments arrive
#: BEYOND the caller's limit, so an unbounded fan-out would flood the 5-slot
#: hook injection — the truncation problem ADR-0007 exists to fix.
MAX_RESOLVED_BY_ATTACHMENTS = 3


#: tsquery metacharacters stripped from OR-broadening tokens. The OR query goes
#: through ``to_tsquery`` (NOT ``plainto_tsquery``), which parses these as
#: operators — a raw user token like ``foo(bar`` used to 500 the whole recall
#: with a PostgresSyntaxError.
_TSQUERY_STRIP_TABLE = str.maketrans("", "", "&|!():*'\"<>[]{}")


def _sanitize_tsquery_tokens(words: list[str]) -> list[str]:
    """Strip tsquery metacharacters from each token, drop empties, drop repeats.

    Deduplication is free by construction: ``a | a`` is the same tsquery as ``a``, so
    collapsing repeats cannot change which rows match or how they rank. It does shrink
    the query Postgres has to evaluate — a long prompt repeats common words heavily
    (one real 124-term prompt carried ``question`` four times and ``one`` five), and
    every duplicate is another term the OR has to scan for.

    First-seen order is kept so the tsquery stays readable in a log line or an EXPLAIN.
    """
    cleaned = (w.translate(_TSQUERY_STRIP_TABLE) for w in words)
    seen: set[str] = set()
    out: list[str] = []
    for w in cleaned:
        if not w:
            continue
        key = w.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(w)
    return out


def _flag_on(env_name: str) -> bool:
    """Interpret an on/off feature-flag env var. Truthy: 1/true/yes/on (case-insensitive)."""
    return os.environ.get(env_name, "").strip().lower() in {"1", "true", "yes", "on"}


def embeddings_enabled() -> bool:
    """Whether the dense leg + embed-on-write are enabled (read live, default off)."""
    return _flag_on(EMBEDDINGS_FLAG_ENV)


def graph_enabled() -> bool:
    """Whether the concept-graph leg is enabled (read live, default off)."""
    return _flag_on(GRAPH_FLAG_ENV)


def _lexical_score_expr(sort_by: str) -> str:
    """The EXACT current hybrid relevance blend, keyed by ``sort_by``.

    Verbatim from the inline recall bodies: the additive ts_rank/importance blend that
    must be preserved byte-for-byte when both leg flags are off.
    """
    if sort_by == "importance":
        return "(ts_rank(search_vector, query) * 0.4 + importance * 0.6)"
    return "(ts_rank(search_vector, query) * 0.7 + importance * 0.3)"


async def _lexical_recall(
    conn: Any,
    *,
    user_id: str,
    query_text: str,
    sort_by: str,
    category: Optional[str],
    limit: int,
) -> list[Any]:
    """Run the CURRENT lexical recall SQL verbatim and return the ordered rows.

    This is the flags-off no-op path. It reproduces, exactly, the AND-match +
    relevance-bounded OR-broaden fallback that previously lived inline in both
    ``recall_memories`` and ``memory_recall`` — same columns, same ordering, same
    OR-broaden floor — so flags-off behaviour is byte-identical to today.
    """
    rows = await _and_match(
        conn, user_id=user_id, query_text=query_text, sort_by=sort_by,
        category=category, limit=limit,
    )
    return await _or_broaden(
        conn, rows, user_id=user_id, query_text=query_text, category=category, limit=limit,
    )


async def _and_match(
    conn: Any,
    *,
    user_id: str,
    query_text: str,
    sort_by: str,
    category: Optional[str],
    limit: int,
) -> list[Any]:
    """The precise ``plainto_tsquery`` match: every query word must be present."""
    hybrid_score = _lexical_score_expr(sort_by)
    order_clause = f"{hybrid_score} DESC"
    if sort_by == "recency":
        order_clause = "created_at DESC"

    viewer = viewer_for(user_id)
    category_filter = ""
    params: list[Any] = [user_id, query_text, limit]
    if category:
        category_filter = "AND category = $4"
        params.append(category)
    visibility = visible_clause(viewer, params)

    with metrics.RECALL_LEG_LATENCY.labels(leg="and").time():
        rows = await conn.fetch(
            f"""
            SELECT id, content, category, tags, importance, is_sensitive,
                   ts_rank(search_vector, query) AS rank,
                   created_at, updated_at, user_id AS owner,
                   CASE WHEN user_id = $1 THEN NULL ELSE user_id END AS shared_by
            FROM memories, plainto_tsquery('english', $2) query
            WHERE deleted_at IS NULL
              AND (search_vector @@ query OR $2 = '')
              {category_filter}
              {visibility}
            ORDER BY {order_clause}
            LIMIT $3
            """,
            *params,
        )

    return list(rows)


async def _or_broaden(
    conn: Any,
    rows: list[Any],
    *,
    user_id: str,
    query_text: str,
    category: Optional[str],
    limit: int,
) -> list[Any]:
    """Fill ``rows`` up to ``limit`` with OR-match rows that clear the relevance floor.

    The costliest step of recall: a few common words OR-ed together match a large share
    of the store, and every match is ranked. Unlike the AND-match's plainto_tsquery, this
    goes through to_tsquery, which PARSES its input — so tokens are sanitized of tsquery
    metacharacters first, and a residual syntax error degrades to the AND rows already in
    hand (recall runs on every prompt; a weird query string must never 500 it).
    """
    all_rows = list(rows)
    viewer = viewer_for(user_id)
    if len(all_rows) < limit and query_text:
        words = query_text.split()
        tokens = _sanitize_tsquery_tokens(words)
        if len(words) > 1 and tokens:
            or_tsquery = " | ".join(tokens)
            or_params: list[Any] = [user_id, or_tsquery, limit]
            or_cat_filter = ""
            if category:
                or_cat_filter = "AND category = $4"
                or_params.append(category)
            or_visibility = visible_clause(viewer, or_params)
            seen_ids = {r["id"] for r in all_rows}
            try:
                with metrics.RECALL_LEG_LATENCY.labels(leg="or").time():
                    or_rows = await conn.fetch(
                        f"""
                        SELECT id, content, category, tags, importance, is_sensitive,
                               ts_rank(search_vector, query) AS rank,
                               created_at, updated_at, user_id AS owner,
                               CASE WHEN user_id = $1 THEN NULL ELSE user_id END AS shared_by
                        FROM memories, to_tsquery('english', $2) query
                        WHERE deleted_at IS NULL
                          AND search_vector @@ query
                          {or_cat_filter}
                          {or_visibility}
                        ORDER BY ts_rank(search_vector, query) DESC
                        LIMIT $3
                        """,
                        *or_params,
                    )
            except asyncpg.PostgresSyntaxError as exc:
                logger.warning(
                    "OR-broadening tsquery %r rejected by to_tsquery, keeping AND results: %s",
                    or_tsquery,
                    exc,
                )
                or_rows = []
            # The relevance floor, applied here rather than in the WHERE clause — see
            # OR_BROADEN_MIN_RANK for why the two are equivalent and why this one is
            # cheaper. `rank` is NULL-free: the query always selects ts_rank.
            all_rows = all_rows + [
                r
                for r in or_rows
                if r["id"] not in seen_ids and r["rank"] > OR_BROADEN_MIN_RANK
            ]
            all_rows = all_rows[:limit]

    return all_rows


def _vector_literal(vec: list[float]) -> str:
    """Render a float vector as a pgvector/halfvec text literal (``[a,b,c]``)."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


async def _dense_recall(
    conn: Any,
    *,
    user_id: str,
    qvec: list[float],
    category: Optional[str],
) -> list[Any]:
    """Run the dense ANN leg: nearest neighbours by cosine ``<=>`` over the HNSW index.

    Sensitive rows have a NULL embedding, so ``embedding IS NOT NULL`` is also the hard
    privacy gate that keeps them out of the dense leg entirely (ADR-0003). Selects the
    same projection as the lexical leg (``rank`` is left as the dense rank position,
    filled by the caller) so a dense-only candidate carries the full row fields the
    response serializers expect.
    """
    category_filter = ""
    # $1 user_id (owner/shared_by CASE), $2 qvec, $3 dense limit, [$4 category], visibility
    params: list[Any] = [user_id, _vector_literal(qvec), _DENSE_LIMIT]
    if category:
        category_filter = "AND category = $4"
        params.append(category)
    viewer = viewer_for(user_id)
    visibility = visible_clause(viewer, params)
    sql = f"""
            SELECT id, content, category, tags, importance, is_sensitive,
                   0.0::float4 AS rank,
                   created_at, updated_at, user_id AS owner,
                   CASE WHEN user_id = $1 THEN NULL ELSE user_id END AS shared_by
            FROM memories
            WHERE embedding IS NOT NULL
              AND deleted_at IS NULL
              {category_filter}
              {visibility}
            ORDER BY embedding <=> $2::halfvec
            LIMIT $3
            """
    if viewer.reads_all:
        return list(await conn.fetch(sql, *params))
    # HNSW filters AFTER it picks its ef_search (40) candidates, so for a caller who can
    # read few rows the plain scan returns the global nearest neighbours, all hidden, and
    # an empty leg (read.dense-not-starved). An iterative scan keeps walking the index
    # until the limit is met or hnsw.max_scan_tuples (20,000) is reached; strict_order
    # keeps the distance order exact. SET LOCAL ends with the transaction, so the pooled
    # connection goes back unchanged. pgvector >= 0.8 (live: 0.8.7).
    async with conn.transaction():
        await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        return list(await conn.fetch(sql, *params))


def _fuse(
    lexical_rows: list[Any],
    dense_rows: list[Any],
    *,
    limit: int,
) -> list[Any]:
    """Weighted-RRF fuse the lexical + dense legs, with importance as a POST-fusion multiplier.

    Each leg contributes ``weight / (_RRF_K + rank)`` to a memory's fused score; the
    SHARED candidate pool means a dense-only hit competes on its own RRF mass. importance
    is applied AFTER fusion as ``final = fused * (0.7 + 0.3*importance)`` — never fused as a
    leg (ADR-0005). Returns the original row objects (lexical preferred for full fields),
    reordered by ``final`` and capped to ``limit``. The sort is stable, so equal-score ids
    keep their first-seen (lexical-then-dense) order.
    """
    scores: dict[Any, float] = {}
    row_by_id: dict[Any, Any] = {}

    def accumulate(rows: list[Any], weight: float) -> None:
        for rank, row in enumerate(rows, start=1):
            mid = row["id"]
            scores[mid] = scores.get(mid, 0.0) + weight / (_RRF_K + rank)
            # Prefer the lexical row object (richer, already present); only fill from the
            # dense leg for ids the lexical leg never returned.
            if mid not in row_by_id:
                row_by_id[mid] = row

    accumulate(lexical_rows, _W_LEX)
    accumulate(dense_rows, _W_DENSE)

    def final_score(mid: Any) -> float:
        row = row_by_id[mid]
        importance = float(row["importance"]) if row["importance"] is not None else 0.0
        return scores[mid] * (0.7 + 0.3 * importance)

    ordered_ids = sorted(scores, key=final_score, reverse=True)

    # Observability: the dense leg's live contribution (production counterpart of
    # the offline paraphrase-win). Counted at the single fusion point so both
    # recall surfaces are covered identically.
    if dense_rows:
        metrics.DENSE_CANDIDATE_RECALLS.inc()
        lexical_ids = {r["id"] for r in lexical_rows}
        dense_only_served = sum(
            1 for mid in ordered_ids[: min(5, limit)] if mid not in lexical_ids
        )
        if dense_only_served:
            metrics.DENSE_ONLY_TOP5.inc(dense_only_served)

    return [row_by_id[mid] for mid in ordered_ids[:limit]]


async def _dense_leg(
    conn: Any,
    pool: Any,
    *,
    user_id: str,
    query_text: str,
    category: Optional[str],
    embedder: Optional[Embedder],
) -> list[Any]:
    """Embed the query and run the HNSW search; ``[]`` on ANY failure.

    Degrade-safe (asymmetry fix vs the write path). embed_query is a BLOCKING call — a
    network round-trip for Voyage, a model inference for the ONNX backend — so it runs
    OFF the event loop via to_thread (a hung hosted API or slow local model must not stall
    recall). ANY embedder/query failure (Voyage 5xx/timeout, a model-load error, an
    HNSW/halfvec query error, no free pooled connection) is swallowed: _fuse(lexical, [])
    reduces to lexical order, so a dense-backend outage degrades to lexical-only — never a
    500. Recall runs on every prompt; the lexical leg must always be returnable.

    With a ``pool`` the search runs on its own pooled connection so it can overlap the
    lexical leg (an asyncpg connection runs one query at a time); without one it uses
    ``conn``, and the caller runs the legs in sequence.
    """
    try:
        emb = embedder or select_embedder()
        with metrics.RECALL_LEG_LATENCY.labels(leg="embed").time():
            qvec = await asyncio.to_thread(emb.embed_query, query_text)
        with metrics.RECALL_LEG_LATENCY.labels(leg="dense").time():
            if pool is None:
                return await _dense_recall(conn, user_id=user_id, qvec=qvec, category=category)
            async with pool.acquire() as dense_conn:
                return await _dense_recall(
                    dense_conn, user_id=user_id, qvec=qvec, category=category
                )
    except Exception as exc:  # noqa: BLE001 - degrade to lexical on any dense-leg failure
        logger.warning("dense recall leg failed, falling back to lexical: %s", exc)
        return []


async def _fused_recall(
    conn: Any,
    *,
    user_id: str,
    query_text: str,
    sort_by: str,
    category: Optional[str],
    limit: int,
    pool: Any = None,
    embedder: Optional[Embedder] = None,
) -> list[Any]:
    """The ONE recall helper both Postgres entry points call.

    Flags off (default) ⇒ verbatim lexical no-op (:func:`_lexical_recall`). With the
    embeddings flag on, the dense leg joins a shared weighted-RRF pool with importance as
    a post-fusion multiplier. The graph leg is gated by :func:`graph_enabled` and lands in
    a later slice; until then a graph-only flag still engages fusion (lexical leg only),
    which is harmless. Callers keep their own response-shaping loops; this returns the
    ordered rows.

    Given a ``pool``, the dense leg (embed + HNSW search) runs CONCURRENTLY with the
    lexical leg on a second pooled connection, so a recall waits for the slower of the two
    rather than their sum. Both legs are read-only and fusion only starts once both have
    finished, so the served rows are the same as running them in sequence.

    For a query of ``_OR_SKIP_MIN_WORDS`` words or more, the lexical leg is the AND-match
    alone, and the OR-broaden runs only when the two legs together return fewer than
    ``limit`` distinct rows: when the dense leg failed, or returned few rows.
    """
    if not (embeddings_enabled() and query_text):
        lexical_rows = await _lexical_recall(
            conn,
            user_id=user_id,
            query_text=query_text,
            sort_by=sort_by,
            category=category,
            limit=limit,
        )
        if not (embeddings_enabled() or graph_enabled()):
            # TRUE no-op: byte-identical to the current lexical recall.
            return lexical_rows
        # graph leg: phase-2 (MEMORY_GRAPH_ENABLED) — production graph module lands later.
        return _fuse(lexical_rows, [], limit=limit)

    dense = _dense_leg(
        conn,
        pool,
        user_id=user_id,
        query_text=query_text,
        category=category,
        embedder=embedder,
    )
    # Short queries keep the full lexical leg (AND + OR-broaden) running beside the dense
    # leg, exactly as before. Long ones run the AND-match alone and broaden only if the
    # two legs together fall short of `limit` (see _OR_SKIP_MIN_WORDS).
    broaden_later = len(query_text.split()) >= _OR_SKIP_MIN_WORDS
    lexical_leg = _and_match if broaden_later else _lexical_recall
    loop = asyncio.get_running_loop()
    started = loop.time()
    # Without a pool there is one connection and it serves one query at a time, so the
    # dense leg waits for the lexical one.
    dense_task = asyncio.ensure_future(dense) if pool is not None else None
    or_task: "Optional[asyncio.Future[list[Any]]]" = None
    try:
        lexical_rows = await lexical_leg(
            conn,
            user_id=user_id,
            query_text=query_text,
            sort_by=sort_by,
            category=category,
            limit=limit,
        )
        if dense_task is None:
            dense_rows = await dense
        else:
            if broaden_later:
                # Hedge: a dense leg that fails usually fails within milliseconds and the
                # broaden starts right after it. One that hangs (no free pooled connection,
                # a stuck GPU) would hold an outage's broaden back, so past _OR_HEDGE_S it
                # starts on this connection, which the AND-match has finished with, and is
                # cancelled below if the dense leg then fills the list.
                remaining = _OR_HEDGE_S - (loop.time() - started)
                done, _ = await asyncio.wait({dense_task}, timeout=max(remaining, 0.0))
                if not done:
                    or_task = asyncio.ensure_future(
                        _or_broaden(
                            conn, lexical_rows, user_id=user_id, query_text=query_text,
                            category=category, limit=limit,
                        )
                    )
            dense_rows = await dense_task
        if broaden_later and (
            len({r["id"] for r in lexical_rows} | {r["id"] for r in dense_rows}) < limit
        ):
            if or_task is None:
                lexical_rows = await _or_broaden(
                    conn, lexical_rows, user_id=user_id, query_text=query_text,
                    category=category, limit=limit,
                )
            else:
                lexical_rows = await or_task
                or_task = None
    finally:
        # A lexical failure still raises (the endpoint counts it as a recall error), and a
        # leg still in flight is cancelled with it. A hedged broaden the dense leg made
        # unnecessary is cancelled too; awaiting it lets asyncpg finish cancelling the
        # query before the caller reuses the connection.
        if dense_task is not None:
            dense_task.cancel()
        else:
            dense.close()  # no-op once awaited
        if or_task is not None:
            or_task.cancel()
            await asyncio.gather(or_task, return_exceptions=True)

    return _fuse(lexical_rows, dense_rows, limit=limit)


# ── ADR-0007 link semantics: recall post-processing ─────────────────────────


async def _fetch_edges_touching(conn: Any, user_id: str, ids: list[int]) -> list[Any]:
    """One batched query for every edge of ``ids`` (either direction, all four types)."""
    return list(
        await conn.fetch(
            """
            SELECT id, src_id, dst_id, link_type, created_at
            FROM memory_links
            WHERE user_id = $1 AND (src_id = ANY($2::int[]) OR dst_id = ANY($2::int[]))
            """,
            user_id,
            ids,
        )
    )


async def apply_link_semantics(
    conn: Any,
    *,
    user_id: str,
    rows: list[Any],
    max_attachments: int = MAX_RESOLVED_BY_ATTACHMENTS,
) -> list[dict[str, Any]]:
    """Post-ranking step giving each ADR-0007 link type its Recall behaviour.

    Runs AFTER retrieval on the already-ranked ``rows`` (so every sort mode and
    every fusion path gets it) and returns one result dict per served memory:
    ``{"row": <record>, "redirected_from": id|None, "attached_via": {...}|None,
    "links": [{"type", "dir", "id"}, ...]}``. The caller keeps its own
    response-shaping (sensitive redaction applies uniformly to every served row).

    (a) **supersedes redirects**: a ranked memory with an INCOMING supersedes
        edge is replaced by its chain head (newest superseder at each fan-in;
        visited set + depth cap), at the same rank, marked ``redirected_from``;
        if the head also ranked, the duplicate folds into the best rank.
    (b) **resolved-by auto-attaches**: each surviving result's outgoing
        resolved-by targets are APPENDED as extra results (never consuming the
        caller's limit), marked ``attached_via``, capped per response.
    (c) **links summary**: every served result lists its edges, all four types,
        both directions.

    Edge lookups are batched — ONE touching-query for the ranked set, plus one
    per supersedes hop / new-node group — never per-row N+1. The no-links common
    case costs exactly one query.
    """
    if not rows:
        return []

    ids0 = [r["id"] for r in rows]
    row_by_id: dict[int, Any] = {r["id"]: r for r in rows}

    edges_seen: set[int] = set()
    incoming_sup: dict[int, list[Any]] = {}  # dst -> incoming supersedes edges
    outgoing_res: dict[int, list[Any]] = {}  # src -> outgoing resolved-by edges
    touching: dict[int, list[Any]] = {}  # node -> every edge touching it

    def _ingest(fetched: list[Any]) -> None:
        for e in fetched:
            if e["id"] in edges_seen:
                continue
            edges_seen.add(e["id"])
            if e["link_type"] == "supersedes":
                incoming_sup.setdefault(e["dst_id"], []).append(e)
            elif e["link_type"] == "resolved-by":
                outgoing_res.setdefault(e["src_id"], []).append(e)
            touching.setdefault(e["src_id"], []).append(e)
            touching.setdefault(e["dst_id"], []).append(e)

    # Links are the caller's own, but an end may be a memory they cannot read (a share
    # was revoked). Edges touching such a memory are dropped before any semantics run,
    # so a hidden head never redirects, a hidden target never takes an attach slot, and
    # no summary lists a hidden id. An admin reads everything, so nothing is checked.
    viewer = viewer_for(user_id)
    readable: set[int] = set(ids0)
    unreadable: set[int] = set()

    async def _readable_edges(fetched: list[Any]) -> list[Any]:
        if viewer.reads_all:
            return fetched
        unknown = {e[end] for e in fetched for end in ("src_id", "dst_id")} - readable - unreadable
        if unknown:
            ok = await readable_ids(conn, viewer, unknown)
            readable.update(ok)
            unreadable.update(unknown - ok)
        return [e for e in fetched if e["src_id"] in readable and e["dst_id"] in readable]

    _ingest(await _readable_edges(await _fetch_edges_touching(conn, user_id, ids0)))

    # Pull the supersedes chains hop by hop (batched per hop, capped) so each
    # per-memory walk below has its full chain in hand.
    chain_nodes_fetched: set[int] = set(ids0)
    for _ in range(SUPERSEDES_DEPTH_CAP):
        frontier = sorted(
            {e["src_id"] for es in incoming_sup.values() for e in es} - chain_nodes_fetched
        )
        if not frontier:
            break
        _ingest(
            await _readable_edges(
                list(
                    await conn.fetch(
                        """
                        SELECT id, src_id, dst_id, link_type, created_at
                        FROM memory_links
                        WHERE user_id = $1 AND link_type = 'supersedes' AND dst_id = ANY($2::int[])
                        """,
                        user_id,
                        frontier,
                    )
                )
            )
        )
        chain_nodes_fetched.update(frontier)

    def _chain_head(start: int) -> int:
        """Follow incoming supersedes edges to the newest chain head (bounded)."""
        current = start
        visited = {start}
        for _ in range(SUPERSEDES_DEPTH_CAP):
            sups = incoming_sup.get(current)
            if not sups:
                break
            newest = max(sups, key=lambda e: (e["created_at"], e["id"]))
            nxt = newest["src_id"]
            if nxt in visited:  # pre-existing cycle in data: stop where we are
                break
            visited.add(nxt)
            current = nxt
        return current

    # (a) substitute heads in place, then dedupe keeping the best (earliest) rank.
    slots: list[tuple[int, Optional[int]]] = []
    for r in rows:
        head = _chain_head(r["id"])
        slots.append((head, r["id"] if head != r["id"] else None))
    served: set[int] = set()
    final_slots: list[tuple[int, Optional[int]]] = []
    for fid, redirected_from in slots:
        if fid in served:
            continue
        served.add(fid)
        final_slots.append((fid, redirected_from))

    # Heads that never ranked need their edges (links summary + their own
    # resolved-by fan-out) — one batched query.
    head_ids_new = [fid for fid, _ in final_slots if fid not in row_by_id]
    if head_ids_new:
        _ingest(await _readable_edges(await _fetch_edges_touching(conn, user_id, head_ids_new)))

    # (b) resolved-by attachments from every SURVIVING result, capped per response.
    final_ids = {fid for fid, _ in final_slots}
    attachments: list[tuple[int, int]] = []  # (target_id, source_id)
    attached: set[int] = set()
    for fid, _ in final_slots:
        if len(attachments) >= max_attachments:
            break
        for e in sorted(outgoing_res.get(fid, ()), key=lambda e: (e["created_at"], e["id"])):
            if len(attachments) >= max_attachments:
                break
            target = e["dst_id"]
            if target in final_ids or target in attached:
                continue
            attachments.append((target, fid))
            attached.add(target)

    # Attach targets outside every set fetched so far still need their edges.
    edges_covered = set(ids0) | set(head_ids_new)
    attach_ids_uncovered = [t for t, _ in attachments if t not in edges_covered]
    if attach_ids_uncovered:
        _ingest(await _readable_edges(await _fetch_edges_touching(conn, user_id, attach_ids_uncovered)))

    # One row fetch for every served id that wasn't in the ranked set. Uses the
    # same projection as the retrieval legs (rank 0.0: these rows earned their
    # slot via a link, not a lexical score).
    missing_row_ids = [
        mid
        for mid in [fid for fid, _ in final_slots] + [t for t, _ in attachments]
        if mid not in row_by_id
    ]
    if missing_row_ids:
        # A redirect head or attach target the caller cannot read is simply not fetched:
        # the head falls back to the ranked original and the attachment is skipped below.
        row_params: list[Any] = [user_id, missing_row_ids]
        visibility = visible_clause(viewer_for(user_id), row_params)
        fetched_rows = await conn.fetch(
            f"""
            SELECT id, content, category, tags, importance, is_sensitive,
                   0.0::float4 AS rank,
                   created_at, updated_at, user_id AS owner,
                   CASE WHEN user_id = $1 THEN NULL ELSE user_id END AS shared_by
            FROM memories
            WHERE deleted_at IS NULL AND id = ANY($2::int[])
              {visibility}
            """,
            *row_params,
        )
        for r in fetched_rows:
            row_by_id[r["id"]] = r

    def _links_summary(mid: int) -> list[dict[str, Any]]:
        summary = []
        for e in sorted(touching.get(mid, ()), key=lambda e: (e["created_at"], e["id"])):
            if e["src_id"] == mid:
                summary.append({"type": e["link_type"], "dir": "out", "id": e["dst_id"]})
            else:
                summary.append({"type": e["link_type"], "dir": "in", "id": e["src_id"]})
        return summary

    results: list[dict[str, Any]] = []
    for fid, redirected_from in final_slots:
        row = row_by_id.get(fid)
        if row is None:
            # The head row is gone (deleted after linking). Fall back to the
            # superseded original — it ranked; better stale than a dropped slot.
            if redirected_from is not None and redirected_from in row_by_id:
                results.append(
                    {
                        "row": row_by_id[redirected_from],
                        "redirected_from": None,
                        "attached_via": None,
                        "links": _links_summary(redirected_from),
                    }
                )
            continue
        results.append(
            {
                "row": row,
                "redirected_from": redirected_from,
                "attached_via": None,
                "links": _links_summary(fid),
            }
        )

    for target, source in attachments:
        row = row_by_id.get(target)
        if row is None:
            continue  # dangling resolved-by to a deleted memory
        results.append(
            {
                "row": row,
                "redirected_from": None,
                "attached_via": {"type": "resolved-by", "source": source},
                "links": _links_summary(target),
            }
        )

    # Observability: link semantics firing in production — each redirect is
    # stale vocabulary landing on current truth; each attach is a symptom query
    # delivered its root cause without a second lookup.
    redirects_served = sum(1 for r in results if r["redirected_from"] is not None)
    attaches_served = sum(1 for r in results if r["attached_via"] is not None)
    if redirects_served:
        metrics.LINK_REDIRECTS.inc(redirects_served)
    if attaches_served:
        metrics.LINK_ATTACHES.inc(attaches_served)

    return results


async def _embed_and_persist(pool: Any, memory_id: int, content: str, embedder: Embedder) -> None:
    """Embed ``content`` off the hot path and persist it to ``memories.embedding``.

    Runs the CPU-bound embedder in a threadpool, then UPDATEs the row on its OWN pooled
    connection. Best-effort: any failure is logged, never raised (the store already
    succeeded; a missing embedding just means that row falls back to lexical recall).
    """
    try:
        vec = await asyncio.to_thread(embedder.embed_document, content, is_sensitive=False)
        if vec is None:  # defensive — sensitive rows are filtered before scheduling
            return
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE memories SET embedding = $1 WHERE id = $2",
                _vector_literal(vec),
                memory_id,
            )
        metrics.EMBED_WRITE.labels(status="ok").inc()
    except Exception as exc:  # noqa: BLE001 - never break the store on an embed failure
        metrics.EMBED_WRITE.labels(status="failed").inc()
        logger.warning("embed-on-write failed for memory %s: %s", memory_id, exc)


def schedule_embedding(
    pool: Any,
    memory_id: int,
    content: str,
    *,
    is_sensitive: bool,
) -> "Optional[asyncio.Task[None]]":
    """Schedule embed-on-write for a freshly stored memory, OFF the hot path.

    Returns immediately (the store response is never blocked). Returns ``None`` — i.e.
    schedules nothing — when the embeddings flag is off OR the row is sensitive (sensitive
    content is never embedded; ADR-0003). Otherwise fires an ``asyncio`` task and returns
    it (so the event loop tracks it and tests can await it).
    """
    if is_sensitive or not embeddings_enabled():
        return None
    embedder = select_embedder()
    task = asyncio.create_task(_embed_and_persist(pool, memory_id, content, embedder))
    # Hold a strong ref until the task finishes so it can't be GC'd mid-flight.
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task
