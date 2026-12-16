"""Which memories a caller may read (specs/001-read-isolation).

A caller reads the memories they own, the memories shared with them, and the memories
shared with a group they belong to. A share is a row in ``memory_shares`` or
``tag_shares`` whose ``shared_with`` is a user id or ``group:<name>``. Members of the
group named ``admin`` read every memory.

Groups come from ``MEMORY_GROUPS``, a JSON object of group name to member user ids, set
in the claude-memory Terraform stack. Every read query adds :func:`visible_clause`, so
the rule is written once.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

GROUPS_ENV = "MEMORY_GROUPS"
ADMIN_GROUP = "admin"
#: A share target naming a group. auth.py refuses user ids that start with it, so a user
#: can never be mistaken for a group.
GROUP_PREFIX = "group:"

#: Lower-case so ``group:Shop`` and ``group:shop`` cannot be two targets, and short
#: enough that ``group:<name>`` fits the 100-character ``shared_with`` field.
_GROUP_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")


def parse_groups(raw: str) -> tuple[dict[str, frozenset[str]], list[str]]:
    """Read ``MEMORY_GROUPS`` into group name -> members, plus what could not be used.

    Fails closed. A bad entry is dropped and the others load; a value that is not a JSON
    object yields no groups at all. Either way nobody gains access from a broken
    setting, and the startup log says what was dropped.
    """
    if not raw.strip():
        return {}, []
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, [f"{GROUPS_ENV} is not valid JSON, so no groups are configured: {exc}"]
    if not isinstance(parsed, dict):
        return {}, [f"{GROUPS_ENV} is not a JSON object, so no groups are configured"]

    groups: dict[str, frozenset[str]] = {}
    problems: list[str] = []
    entries: dict[Any, Any] = parsed
    for name, members in entries.items():
        if not isinstance(name, str) or not _GROUP_NAME.match(name):
            problems.append(f"{GROUPS_ENV} group {str(name)!r} dropped: the name must match {_GROUP_NAME.pattern}")
            continue
        if not isinstance(members, list):
            problems.append(f"{GROUPS_ENV} group {name!r} dropped: members must be a list of user ids")
            continue
        valid = frozenset(m for m in members if isinstance(m, str) and m.strip())
        if len(valid) != len(members):
            problems.append(f"{GROUPS_ENV} group {name!r}: members that are not non-empty strings were dropped")
        groups[name] = valid
    return groups, problems


GROUP_MEMBERS, GROUPS_PROBLEMS = parse_groups(os.environ.get(GROUPS_ENV, ""))


def group_names() -> list[str]:
    return sorted(GROUP_MEMBERS)


def is_unknown_group_target(target: str) -> bool:
    """True for ``group:<name>`` when no such group is configured."""
    return target.startswith(GROUP_PREFIX) and target[len(GROUP_PREFIX):] not in GROUP_MEMBERS


@dataclass(frozen=True)
class Viewer:
    user_id: str
    reads_all: bool
    #: Every ``shared_with`` value that reaches this caller: their id and their groups.
    share_targets: tuple[str, ...]


def viewer_for(user_id: str, members: dict[str, frozenset[str]] | None = None) -> Viewer:
    groups = GROUP_MEMBERS if members is None else members
    mine = sorted(name for name, users in groups.items() if user_id in users)
    return Viewer(
        user_id=user_id,
        reads_all=ADMIN_GROUP in mine,
        share_targets=(user_id, *(GROUP_PREFIX + name for name in mine)),
    )


def visible_clause(viewer: Viewer, params: list[Any], table: str = "memories") -> str:
    """``AND (...)`` limiting ``table`` to rows ``viewer`` may read, or ``""`` for an admin.

    Appends the clause's two parameters to ``params`` and numbers them from its current
    length, so it composes with any query built as a growing parameter list. An admin
    gets no clause and no parameters: their SQL, and so their results, stay as before.
    """
    if viewer.reads_all:
        return ""
    params.append(viewer.user_id)
    user = f"${len(params)}"
    params.append(list(viewer.share_targets))
    targets = f"${len(params)}::text[]"
    return f"""AND ({table}.user_id = {user}
              OR EXISTS (SELECT 1 FROM memory_shares vis_ms
                         WHERE vis_ms.memory_id = {table}.id AND vis_ms.shared_with = ANY({targets}))
              OR EXISTS (SELECT 1 FROM tag_shares vis_ts
                         WHERE vis_ts.owner_id = {table}.user_id
                           AND vis_ts.shared_with = ANY({targets})
                           AND vis_ts.tag = ANY(SELECT trim(vis_t)
                                                FROM unnest(string_to_array({table}.tags, ',')) AS vis_t)))"""


async def readable_ids(conn: Any, viewer: Viewer, ids: "set[int] | list[int]") -> set[int]:
    """The subset of ``ids`` that ``viewer`` may read and that still exists."""
    if not ids:
        return set()
    params: list[Any] = [sorted(ids)]
    clause = visible_clause(viewer, params)
    rows = await conn.fetch(
        f"SELECT id FROM memories WHERE id = ANY($1::int[]) AND deleted_at IS NULL {clause}",
        *params,
    )
    return {r["id"] for r in rows}
