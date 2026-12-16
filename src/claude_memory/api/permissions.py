"""Permission checking for shared memories."""

import asyncpg  # type: ignore[import-untyped]

from claude_memory.api.visibility import viewer_for


async def check_memory_permission(
    conn: asyncpg.Connection, memory_id: int, user_id: str, required: str
) -> tuple[bool, str | None]:
    """Check if user_id has the required permission on memory_id.

    Returns (allowed, owner_id). owner_id is None when the memory does not exist or the
    caller cannot read it, so a hidden memory answers exactly like a missing one
    (read.hidden-looks-missing).
    - Owner always has full access.
    - A member of the admin group may read every memory, but write only as anyone else.
    - Shares are checked in memory_shares and tag_shares, both to the user and to any
      group they are in (``group:<name>``). The strongest matching share wins.
    - required: "read" or "write". "read" is satisfied by either permission.
    """
    row = await conn.fetchrow(
        "SELECT user_id FROM memories WHERE id = $1 AND deleted_at IS NULL",
        memory_id,
    )
    if not row:
        return False, None

    owner_id = row["user_id"]

    # Owner always has access
    if owner_id == user_id:
        return True, owner_id

    viewer = viewer_for(user_id)
    if required == "read" and viewer.reads_all:
        return True, owner_id

    targets = list(viewer.share_targets)
    permissions = await conn.fetch(
        """
        SELECT permission FROM memory_shares
        WHERE memory_id = $1 AND shared_with = ANY($2::text[])
        UNION ALL
        SELECT ts.permission
        FROM tag_shares ts
        JOIN memories m ON m.user_id = ts.owner_id
        WHERE m.id = $1 AND ts.shared_with = ANY($2::text[])
          AND EXISTS (
            SELECT 1 FROM unnest(string_to_array(m.tags, ',')) t
            WHERE trim(t) = ts.tag
          )
        """,
        memory_id, targets,
    )
    granted = {p["permission"] for p in permissions}
    if "write" in granted or (required == "read" and granted):
        return True, owner_id
    if not granted and not viewer.reads_all:
        return False, None
    return False, owner_id
