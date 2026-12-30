"""Tests for the Claude Memory API endpoints."""

import asyncio
import importlib
import json
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from claude_memory.api.auth import AuthUser


# Helpers to build mock asyncpg rows (they behave like dicts with attribute access)
class MockRow(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)


def _make_memory_row(**overrides):
    now = datetime.now(timezone.utc)
    defaults = {
        "id": 1,
        "user_id": "testuser",
        "content": "test content",
        "category": "facts",
        "tags": "",
        "expanded_keywords": "",
        "importance": 0.5,
        "is_sensitive": False,
        "vault_path": None,
        "encrypted_content": None,
        "rank": 0.5,
        "created_at": now,
        "updated_at": now,
        "deleted_at": None,
        "owner": "testuser",
        "shared_by": None,
        "share_permission": None,
    }
    defaults.update(overrides)
    return MockRow(defaults)


@pytest.fixture
def mock_pool():
    """Create a mock asyncpg pool with connection context manager."""
    pool = MagicMock()
    conn = AsyncMock()

    # pool.acquire() returns an async context manager yielding conn
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm

    return pool, conn


@pytest.fixture
def test_user():
    return AuthUser(user_id="testuser")


@pytest.fixture
def client(mock_pool, test_user):
    """Create an AsyncClient with mocked dependencies."""
    pool, conn = mock_pool

    # Reload modules with test API key
    with patch.dict(os.environ, {"API_KEY": "test-key", "API_KEYS": "", "DATABASE_URL": "postgresql://test"}):
        import claude_memory.api.auth as auth_mod
        import claude_memory.api.database as db_mod
        import claude_memory.api.app as app_mod

        importlib.reload(auth_mod)
        importlib.reload(db_mod)
        importlib.reload(app_mod)

        # Override database pool
        db_mod.pool = pool

        # Override auth to return our test user
        async def mock_get_user(authorization: str = ""):
            return test_user

        app_mod.app.dependency_overrides[auth_mod.get_current_user] = mock_get_user

        transport = ASGITransport(app=app_mod.app)
        return AsyncClient(transport=transport, base_url="http://test"), conn, app_mod


@pytest.mark.asyncio
async def test_health_endpoint_no_auth(client):
    ac, conn, app_mod = client
    async with ac:
        resp = await ac.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_auth_check_endpoint(client):
    ac, conn, app_mod = client
    async with ac:
        resp = await ac.get(
            "/api/auth-check",
            headers={"Authorization": "Bearer test-key"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["user_id"] == "testuser"


@pytest.mark.asyncio
async def test_store_memory_creates_record_with_user_id(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=42, category="facts", importance=0.7)

    async with ac:
        resp = await ac.post(
            "/api/memories",
            json={"content": "Python is great", "category": "facts", "importance": 0.7},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == 42
    assert data["category"] == "facts"
    assert data["importance"] == 0.7

    # Verify INSERT was called with user_id
    call_args = conn.fetchrow.call_args
    assert call_args[0][1] == "testuser"  # user_id is the second positional arg


@pytest.mark.asyncio
async def test_recall_returns_all_memories(client):
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        # lexical AND-match (all memories are public)
        [_make_memory_row(id=1, content="user memory", is_sensitive=False, owner="testuser", shared_by=None)],
        [],  # OR-broadening (sparse AND-match, multi-word query)
        [],  # memory_links batch (ADR-0007 post-processing)
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "test query"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    results = data["memories"]
    assert len(results) == 1
    assert results[0]["content"] == "user memory"
    assert results[0]["owner"] == "testuser"


@pytest.mark.asyncio
async def test_recall_default_limit_is_capped(client):
    """Default recall limit must be a small top-N (30), not the whole store.

    Regression for the 'recall returns the entire ~1460-memory store' bug:
    the default was 10000, so a default call returned everything.
    """
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],  # lexical AND-match
        [],                        # memory_links batch (ADR-0007 post-processing)
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "singleword"},  # 1 word -> no OR-broadening
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    # fetch(sql, user_id, query_text, limit[, category]) -> limit is the 4th arg
    first_args = conn.fetch.call_args_list[0].args
    assert first_args[3] == 30, f"default recall limit should be 30, got {first_args[3]}"


@pytest.mark.asyncio
async def test_recall_or_broadening_is_relevance_bounded(client):
    """When the precise AND-match is sparse, the OR-broadening fallback must
    order by relevance (ts_rank) and apply a minimum-rank floor — not pad up to
    `limit` ordered by the importance hybrid (which floods with high-importance
    but irrelevant memories).
    """
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],  # AND-match: 1 row (< limit -> triggers OR)
        [_make_memory_row(id=2)],  # OR-broadening result
        [],                        # memory_links batch (ADR-0007 post-processing)
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "two words"},  # >1 word -> OR-broadening fires
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    assert len(conn.fetch.call_args_list) == 3, "AND, OR-broadening, then the links batch"
    or_sql = conn.fetch.call_args_list[1].args[0]
    assert "ts_rank(search_vector, query) DESC" in or_sql, "OR matches must be ordered by relevance"
    # The floor is enforced in Python rather than as a WHERE predicate — see
    # test_or_broaden_sql_has_no_rank_floor_predicate for why, and
    # test_or_broaden_still_drops_sub_floor_rows for the behaviour it preserves.
    from claude_memory.api import recall as recall_mod

    assert recall_mod.OR_BROADEN_MIN_RANK > 0, "OR matches must have a minimum-rank floor"


@pytest.mark.asyncio
async def test_recall_redacts_sensitive_memories(client):
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [_make_memory_row(id=5, content="[REDACTED]", is_sensitive=True, owner="testuser", shared_by=None)],
        [],  # memory_links batch (ADR-0007 post-processing)
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "secrets"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    results = data["memories"]
    assert "[SENSITIVE" in results[0]["content"]
    assert "secret_get(id=5)" in results[0]["content"]


@pytest.mark.asyncio
async def test_list_returns_all_memories(client):
    ac, conn, app_mod = client
    conn.fetch.return_value = [
        _make_memory_row(id=1, content="mem1", owner="testuser"),
        _make_memory_row(id=2, content="mem2", owner="otheruser"),
    ]

    async with ac:
        resp = await ac.get(
            "/api/memories",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    results = data["memories"]
    assert len(results) == 2
    assert results[0]["owner"] == "testuser"
    assert results[1]["owner"] == "otheruser"


@pytest.mark.asyncio
async def test_delete_only_user_memories(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=10, vault_path=None, preview="test content")
    conn.execute.return_value = None

    async with ac:
        resp = await ac.delete(
            "/api/memories/10",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["deleted"] == 10
    assert "preview" in data

    # Verify both SELECT and DELETE include user_id
    fetchrow_args = conn.fetchrow.call_args
    assert fetchrow_args[0][1] == 10  # memory_id
    assert fetchrow_args[0][2] == "testuser"  # user_id


@pytest.mark.asyncio
async def test_delete_nonexistent_memory_is_idempotent(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = None

    async with ac:
        resp = await ac.delete(
            "/api/memories/999",
            headers={"Authorization": "Bearer test-key"},
        )

    # Idempotent: returns 200 even if already deleted (prevents retry loops)
    assert resp.status_code == 200
    assert resp.json()["preview"] == "[already deleted]"


@pytest.mark.asyncio
async def test_secret_endpoint_returns_plaintext(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(
        id=7, content="my secret value", is_sensitive=False,
        vault_path=None, encrypted_content=None,
    )

    async with ac:
        resp = await ac.post(
            "/api/memories/7/secret",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["id"] == 7
    assert data["content"] == "my secret value"
    assert data["source"] == "plaintext"


@pytest.mark.asyncio
async def test_secret_endpoint_returns_vault_content(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(
        id=8, content="[REDACTED]", is_sensitive=True,
        vault_path="claude-memory/testuser/mem-8", encrypted_content=None,
    )

    with patch("claude_memory.api.app.get_secret", return_value="actual-secret-from-vault"):
        async with ac:
            resp = await ac.post(
                "/api/memories/8/secret",
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["content"] == "actual-secret-from-vault"
    assert data["source"] == "vault"


@pytest.mark.asyncio
async def test_secret_endpoint_nonexistent_returns_404(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = None

    async with ac:
        resp = await ac.post(
            "/api/memories/999/secret",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_import_memories(client):
    ac, conn, app_mod = client
    conn.fetchrow.side_effect = [
        _make_memory_row(id=100, category="facts", importance=0.5),
        _make_memory_row(id=101, category="preferences", importance=0.8),
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/import",
            json=[
                {"content": "fact one", "category": "facts"},
                {"content": "pref one", "category": "preferences", "importance": 0.8},
            ],
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    assert data[0]["id"] == 100
    assert data[1]["id"] == 101


# ─── Sync endpoint tests ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_sync_full_dump_without_since(client):
    ac, conn, app_mod = client
    conn.fetch.return_value = [
        _make_memory_row(id=1, content="mem1", deleted_at=None),
        _make_memory_row(id=2, content="mem2", deleted_at=None),
    ]

    async with ac:
        resp = await ac.get(
            "/api/memories/sync",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["memories"]) == 2
    assert "server_time" in data
    assert data["memories"][0]["id"] == 1
    assert data["memories"][1]["id"] == 2

    # Without since param, should query non-deleted only
    call_args = conn.fetch.call_args
    query = call_args[0][0]
    assert "deleted_at IS NULL" in query


@pytest.mark.asyncio
async def test_sync_incremental_with_since(client):
    ac, conn, app_mod = client
    conn.fetch.return_value = [
        _make_memory_row(id=3, content="updated mem", deleted_at=None),
    ]

    async with ac:
        resp = await ac.get(
            "/api/memories/sync?since=2026-03-14T10:00:00Z",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["memories"]) == 1

    # With since param, should include updated_at filter (includes soft-deleted)
    call_args = conn.fetch.call_args
    query = call_args[0][0]
    assert "updated_at >" in query
    assert "deleted_at IS NULL" not in query


@pytest.mark.asyncio
async def test_sync_includes_soft_deleted_with_since(client):
    ac, conn, app_mod = client
    now = datetime.now(timezone.utc)
    conn.fetch.return_value = [
        _make_memory_row(id=5, content="deleted mem", deleted_at=now),
    ]

    async with ac:
        resp = await ac.get(
            "/api/memories/sync?since=2026-03-14T10:00:00Z",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["memories"]) == 1
    assert data["memories"][0]["deleted_at"] is not None


# ─── Soft delete tests ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_is_soft_delete(client):
    """Delete should SET deleted_at, not DELETE the row."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=10, vault_path=None, preview="test content")
    conn.execute.return_value = None

    async with ac:
        resp = await ac.delete(
            "/api/memories/10",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200

    # Verify the execute call uses UPDATE SET deleted_at, not DELETE
    execute_args = conn.execute.call_args
    query = execute_args[0][0]
    assert "UPDATE" in query
    assert "deleted_at" in query
    assert "DELETE" not in query.upper().split("SET")[0]  # No DELETE before SET


@pytest.mark.asyncio
async def test_delete_excludes_already_deleted(client):
    """DELETE endpoint filters by deleted_at IS NULL and returns idempotent 200."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = None  # Not found because deleted_at IS NULL filter

    async with ac:
        resp = await ac.delete(
            "/api/memories/10",
            headers={"Authorization": "Bearer test-key"},
        )

    # Idempotent: returns 200 even if already soft-deleted
    assert resp.status_code == 200
    assert resp.json()["preview"] == "[already deleted]"

    # Verify query includes deleted_at IS NULL
    call_args = conn.fetchrow.call_args
    query = call_args[0][0]
    assert "deleted_at IS NULL" in query


# ─── Sharing endpoint tests ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_share_memory_creates_record(client):
    """POST /api/memories/{id}/share creates a sharing record."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=10, user_id="testuser")
    conn.execute.return_value = None

    async with ac:
        resp = await ac.post(
            "/api/memories/10/share",
            json={"shared_with": "otheruser", "permission": "read"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["shared"] == 10
    assert data["with"] == "otheruser"
    assert data["permission"] == "read"


@pytest.mark.asyncio
async def test_share_memory_nonexistent_returns_404(client):
    """POST /api/memories/{id}/share returns 404 for non-existent memory."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = None

    async with ac:
        resp = await ac.post(
            "/api/memories/999/share",
            json={"shared_with": "otheruser", "permission": "read"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_unshare_memory(client):
    """DELETE /api/memories/{id}/share/{user} removes sharing."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=10, user_id="testuser")
    conn.execute.return_value = None

    async with ac:
        resp = await ac.delete(
            "/api/memories/10/share/otheruser",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_share_tag_creates_record(client):
    """POST /api/memories/share-tag creates a tag sharing record."""
    ac, conn, app_mod = client
    conn.execute.return_value = None

    async with ac:
        resp = await ac.post(
            "/api/memories/share-tag",
            json={"tag": "python", "shared_with": "otheruser", "permission": "read"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["shared_tag"] == "python"
    assert data["with"] == "otheruser"
    assert data["permission"] == "read"


@pytest.mark.asyncio
async def test_unshare_tag(client):
    """DELETE /api/memories/share-tag removes tag sharing."""
    ac, conn, app_mod = client
    conn.execute.return_value = None

    async with ac:
        resp = await ac.request(
            "DELETE",
            "/api/memories/share-tag",
            json={"tag": "python", "shared_with": "otheruser"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["unshared_tag"] == "python"


@pytest.mark.asyncio
async def test_shared_with_me_returns_shared_memories(client):
    """GET /api/memories/shared-with-me returns individually and tag-shared memories."""
    ac, conn, app_mod = client
    # Mock conn.fetch called twice: individual shares, then tag shares
    # Need to include permission field for the sharing queries
    conn.fetch.side_effect = [
        [_make_memory_row(id=1, content="shared memory", user_id="owner1", shared_by="owner1", permission="read")],  # individual
        [_make_memory_row(id=2, content="tag shared", user_id="owner2", shared_by="owner2", permission="write")],  # tag-shared
    ]

    async with ac:
        resp = await ac.get(
            "/api/memories/shared-with-me",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["memories"]) == 2
    assert data["memories"][0]["id"] == 1
    assert data["memories"][1]["id"] == 2


@pytest.mark.asyncio
async def test_my_shares_returns_outgoing_shares(client):
    """GET /api/memories/my-shares returns outgoing memory and tag shares."""
    ac, conn, app_mod = client
    now = datetime.now(timezone.utc)
    # Mock conn.fetch called twice: memory_shares, then tag_shares
    conn.fetch.side_effect = [
        [MockRow({"memory_id": 1, "shared_with": "user1", "permission": "read", "preview": "memory preview", "created_at": now})],  # memory_shares
        [MockRow({"tag": "python", "shared_with": "user2", "permission": "write", "created_at": now})],  # tag_shares
    ]

    async with ac:
        resp = await ac.get(
            "/api/memories/my-shares",
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["memory_shares"]) == 1
    assert len(data["tag_shares"]) == 1
    assert data["memory_shares"][0]["memory_id"] == 1
    assert data["tag_shares"][0]["tag"] == "python"


@pytest.mark.asyncio
async def test_recall_includes_all_users_memories(client):
    """POST /api/memories/recall returns all users' memories with owner field."""
    ac, conn, app_mod = client
    # Single lexical query returns all memories (public by default)
    conn.fetch.side_effect = [
        [
            _make_memory_row(id=1, content="own memory", owner="testuser", shared_by=None),
            _make_memory_row(id=2, content="other memory", owner="owner1", shared_by="owner1"),
            _make_memory_row(id=3, content="another memory", owner="owner2", shared_by="owner2"),
        ],
        [],  # OR-broadening (sparse AND-match, multi-word query)
        [],  # memory_links batch (ADR-0007 post-processing)
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "test query"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    data = resp.json()
    results = data["memories"]
    assert len(results) == 3
    assert results[0]["owner"] == "testuser"
    assert results[0]["shared_by"] is None
    assert results[1]["owner"] == "owner1"
    assert results[1]["shared_by"] == "owner1"


@pytest.mark.asyncio
async def test_update_shared_memory_with_write_permission(client):
    """PUT /api/memories/{id} succeeds when user has write permission."""
    ac, conn, app_mod = client

    # Mock check_memory_permission to return (True, "owner")
    async def mock_check_permission(conn, memory_id, user_id, perm):
        return (True, "owner")

    with patch("claude_memory.api.app.check_memory_permission", side_effect=mock_check_permission):
        conn.execute.return_value = None

        async with ac:
            resp = await ac.put(
                "/api/memories/10",
                json={"content": "updated content"},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200
    data = resp.json()
    assert data["updated"] == 10


@pytest.mark.asyncio
async def test_update_shared_memory_without_write_fails(client):
    """PUT /api/memories/{id} returns 403 when user lacks write permission."""
    ac, conn, app_mod = client

    # Mock check_memory_permission to return (False, "owner")
    async def mock_check_permission(conn, memory_id, user_id, perm):
        return (False, "owner")

    with patch("claude_memory.api.app.check_memory_permission", side_effect=mock_check_permission):
        async with ac:
            resp = await ac.put(
                "/api/memories/10",
                json={"content": "updated content"},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 403


# ─── ADR-0007: the 1,400-char Memory bound (store + update) ──────────────────

BOUND_MSG = (
    "content exceeds the 1,400-char Memory bound; split into a self-contained "
    "hub Memory plus part-of linked detail Memories (see ADR-0007)"
)


@pytest.mark.asyncio
async def test_store_content_at_bound_is_accepted(client):
    """Exactly 1,400 characters is inside the bound."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=1, category="facts", importance=0.5)

    async with ac:
        resp = await ac.post(
            "/api/memories",
            json={"content": "x" * 1400},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_store_content_over_bound_is_422_with_split_guidance(client):
    """1,401 characters is rejected with the exact ADR-0007 split guidance."""
    ac, conn, app_mod = client

    async with ac:
        resp = await ac.post(
            "/api/memories",
            json={"content": "x" * 1401},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 422
    assert BOUND_MSG in resp.text


@pytest.mark.asyncio
async def test_store_bound_counts_unicode_chars_not_bytes(client):
    """The bound is 1,400 UNICODE CHARACTERS: 1,400 two-byte chars (2,800 UTF-8
    bytes) pass; 1,401 of them fail."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=1, category="facts", importance=0.5)

    async with ac:
        ok = await ac.post(
            "/api/memories",
            json={"content": "я" * 1400},
            headers={"Authorization": "Bearer test-key"},
        )
        too_long = await ac.post(
            "/api/memories",
            json={"content": "я" * 1401},
            headers={"Authorization": "Bearer test-key"},
        )

    assert ok.status_code == 200
    assert too_long.status_code == 422
    assert BOUND_MSG in too_long.text


@pytest.mark.asyncio
async def test_update_content_over_bound_is_422_with_split_guidance(client):
    """The update path enforces the same bound with the same guidance."""
    ac, conn, app_mod = client

    async with ac:
        resp = await ac.put(
            "/api/memories/10",
            json={"content": "x" * 1401},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 422
    assert BOUND_MSG in resp.text


@pytest.mark.asyncio
async def test_update_content_at_bound_is_accepted(client):
    """Exactly 1,400 characters updates fine."""
    ac, conn, app_mod = client

    async def mock_check_permission(conn, memory_id, user_id, perm):
        return (True, "testuser")

    with patch("claude_memory.api.app.check_memory_permission", side_effect=mock_check_permission):
        conn.execute.return_value = None
        async with ac:
            resp = await ac.put(
                "/api/memories/10",
                json={"content": "x" * 1400},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200


# ─── ADR-0007: category canonicalization on write ────────────────────────────


@pytest.mark.parametrize(
    ("written", "stored"),
    [
        ("gotcha", "gotchas"),
        ("project", "projects"),
        ("reference", "references"),
        ("infra", "infrastructure"),
        ("bug", "gotchas"),
        ("incident", "incidents"),
        ("procedures", "runbook"),
        ("Facts", "facts"),  # case-folded before the map
    ],
)
@pytest.mark.asyncio
async def test_store_folds_category_silently(client, written, stored):
    """Known drift twins fold silently to the canonical form (ADR-0007)."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=1, category=stored, importance=0.5)

    async with ac:
        resp = await ac.post(
            "/api/memories",
            json={"content": "categorised", "category": written},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    # INSERT args: (sql, user_id, content, category, ...)
    assert conn.fetchrow.call_args.args[3] == stored


@pytest.mark.asyncio
async def test_store_rejects_non_canonical_category_listing_allowed_set(client):
    """Anything outside the canonical set (and fold map) is a 422 that LISTS the set."""
    ac, conn, app_mod = client

    async with ac:
        resp = await ac.post(
            "/api/memories",
            json={"content": "x", "category": "musings"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 422
    for canonical in (
        "facts", "decisions", "projects", "preferences", "gotchas", "references",
        "infrastructure", "runbook", "lessons", "operations", "post-mortems",
        "people", "incidents", "feedback", "process", "architecture", "sessions",
    ):
        assert canonical in resp.text, f"422 detail must list {canonical}"


@pytest.mark.asyncio
async def test_update_folds_category_and_writes_it(client):
    """The update path canonicalizes too, and category becomes updatable."""
    ac, conn, app_mod = client

    async def mock_check_permission(conn, memory_id, user_id, perm):
        return (True, "testuser")

    with patch("claude_memory.api.app.check_memory_permission", side_effect=mock_check_permission):
        conn.execute.return_value = None
        async with ac:
            resp = await ac.put(
                "/api/memories/10",
                json={"category": "gotcha"},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200
    sql = conn.execute.call_args.args[0]
    assert "category = $" in sql
    assert "gotchas" in conn.execute.call_args.args  # folded value bound


@pytest.mark.asyncio
async def test_update_rejects_non_canonical_category(client):
    ac, conn, app_mod = client

    async with ac:
        resp = await ac.put(
            "/api/memories/10",
            json={"category": "musings"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 422
    assert "facts" in resp.text  # lists the allowed set


# ─── ADR-0005 amendment: default sort_by flips to relevance ──────────────────


@pytest.mark.asyncio
async def test_recall_default_sort_is_relevance(client):
    """With no sort_by in the request, recall must rank by RELEVANCE (the
    ts_rank*0.7 + importance*0.3 blend), not by the importance blend — the
    ADR-0005 amendment protects every caller that forgets the flag."""
    ac, conn, app_mod = client
    conn.fetch.return_value = []

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "singleword"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    sql = conn.fetch.call_args_list[0].args[0]
    assert "ts_rank(search_vector, query) * 0.7 + importance * 0.3" in sql, (
        "default recall must use the relevance blend"
    )
    assert "ts_rank(search_vector, query) * 0.4 + importance * 0.6" not in sql, (
        "default recall must no longer use the importance blend"
    )


@pytest.mark.asyncio
async def test_recall_sort_by_importance_stays_available(client):
    """sort_by=importance remains an explicit option (only the DEFAULT flips)."""
    ac, conn, app_mod = client
    conn.fetch.return_value = []

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "singleword", "sort_by": "importance"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    sql = conn.fetch.call_args_list[0].args[0]
    assert "ts_rank(search_vector, query) * 0.4 + importance * 0.6" in sql


# ─── tsquery metacharacters must never 500 the lexical leg ───────────────────
#
# The OR-broadening fallback used to feed raw query words into to_tsquery();
# tokens with tsquery metacharacters ("foo(bar", "a & b") produced a
# PostgresSyntaxError → 500 on a plain recall. Tokens are now sanitized before
# the OR query is built, and a residual syntax error degrades to the AND rows.


@pytest.mark.asyncio
async def test_recall_tsquery_operator_tokens_are_sanitized(client):
    """'a & b | c!' must not 500: operator tokens drop, 'c!' strips to 'c'."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [],  # AND-match: sparse → OR-broadening fires (multi-word)
        [],  # OR-broadening (sanitized)
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "a & b | c!"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    or_args = conn.fetch.call_args_list[1].args
    assert or_args[2] == "a | b | c"


@pytest.mark.asyncio
async def test_recall_tsquery_paren_token_is_sanitized(client):
    """'foo(bar baz' must not 500: parens are stripped from the OR tokens."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [],
        [],
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "foo(bar baz"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    or_args = conn.fetch.call_args_list[1].args
    assert or_args[2] == "foobar | baz"


@pytest.mark.asyncio
async def test_recall_single_word_with_metachars_is_200(client):
    """'foo(bar' is one word → no OR-broadening; plainto_tsquery handles it."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [[]]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "foo(bar"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    assert conn.fetch.call_count == 1


@pytest.mark.asyncio
async def test_recall_all_operator_query_skips_or_broadening(client):
    """A query that sanitizes to nothing ('& | !') skips the OR query entirely."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [[]]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "& | !"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    assert conn.fetch.call_count == 1, "no OR query when every token sanitizes away"


@pytest.mark.asyncio
async def test_recall_or_syntax_error_falls_back_to_and_rows(client):
    """A residual PostgresSyntaxError in the OR query degrades to the AND rows."""
    import asyncpg

    ac, conn, app_mod = client
    and_row = _make_memory_row(id=1, content="and match")
    conn.fetch.side_effect = [
        [and_row],  # AND-match succeeds
        asyncpg.PostgresSyntaxError("syntax error in tsquery"),  # OR query dies
        [],  # memory_links batch for the surviving AND rows
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "two words"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    memories = resp.json()["memories"]
    assert [m["id"] for m in memories] == [1]


# ─── Shared fused-recall helper (S8) ─────────────────────────────────────────
#
# api/recall._fused_recall is the ONE retrieval helper both recall entry points
# (REST recall_memories + FastMCP memory_recall) call, so the lexical→hybrid logic
# cannot drift between them. The endpoints keep their own response-shaping loops
# (intentionally different); the helper returns the ordered rows.


def _mock_conn():
    """A bare AsyncMock conn with an async-context-manager pool wrapping it."""
    conn = AsyncMock()
    pool = MagicMock()
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm
    return pool, _with_transaction(conn)


def _with_transaction(conn):
    """A caller outside the admin group runs the dense leg inside a transaction
    (api/recall.py, read.dense-not-starved), so a mock conn has to offer one."""
    tx = MagicMock()
    tx.__aenter__ = AsyncMock(return_value=None)
    tx.__aexit__ = AsyncMock(return_value=False)
    conn.transaction = MagicMock(return_value=tx)
    return conn


@pytest.mark.asyncio
async def test_fused_recall_flags_off_runs_verbatim_ts_rank_sql():
    """challenger must_fix #3: with BOTH flags OFF, _fused_recall is a TRUE no-op —
    it runs the EXACT current ts_rank SQL (additive ts_rank*0.7+importance*0.3 blend,
    plainto_tsquery AND-match), NOT an RRF collapse, and returns the DB rows verbatim.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    rows = [_make_memory_row(id=1, rank=0.9), _make_memory_row(id=2, rank=0.1)]
    conn.fetch.return_value = rows

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text="single", sort_by="relevance",
            category=None, limit=30, pool=pool,
        )

    # Returns the lexical rows unchanged (verbatim no-op).
    assert out == rows
    # Exactly the current lexical query ran; no dense/HNSW leg, no RRF.
    assert conn.fetch.call_count == 1
    sql = conn.fetch.call_args_list[0].args[0]
    assert "ts_rank(search_vector, query) * 0.7 + importance * 0.3" in sql
    assert "plainto_tsquery('english'" in sql
    assert "<=>" not in sql  # no dense leg


@pytest.mark.asyncio
async def test_fused_recall_flags_off_importance_sort_uses_current_blend():
    """sort_by='importance' off-flags must use the current 0.4/0.6 blend verbatim."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.return_value = [_make_memory_row(id=1)]

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "", "MEMORY_GRAPH_ENABLED": ""}):
        await recall_mod._fused_recall(
            conn, user_id="u", query_text="single", sort_by="importance",
            category=None, limit=30, pool=pool,
        )

    sql = conn.fetch.call_args_list[0].args[0]
    assert "ts_rank(search_vector, query) * 0.4 + importance * 0.6" in sql


@pytest.mark.asyncio
async def test_fused_recall_flags_off_or_broaden_preserved():
    """The OR-broaden fallback (sparse AND-match) must be byte-identical when flags off."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],  # AND-match: 1 row (< limit -> triggers OR-broaden)
        [_make_memory_row(id=2)],  # OR-broaden result
    ]

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text="two words", sort_by="relevance",
            category=None, limit=30, pool=pool,
        )

    assert conn.fetch.call_count == 2, "OR-broaden must still fire when AND-match is sparse"
    or_sql = conn.fetch.call_args_list[1].args[0]
    assert "ts_rank(search_vector, query) DESC" in or_sql
    # The relevance floor moved from this WHERE clause into Python (same rows, one
    # ts_rank evaluation per row instead of two) — the row set below is what matters.
    assert recall_mod.OR_BROADEN_MIN_RANK > 0
    assert {r["id"] for r in out} == {1, 2}


def _or_broaden_ran(conn) -> bool:
    # The AND-match uses plainto_tsquery; only the OR-broaden calls to_tsquery bare.
    return any(", to_tsquery('english'" in c.args[0] for c in conn.fetch.call_args_list)


#: A prompt past _OR_SKIP_MIN_WORDS, the class where skipping the OR-broaden was measured
#: to help; agent searches are shorter and keep it.
_LONG_PROMPT = " ".join(f"word{i}" for i in range(25))


def _embedder(**kwargs):
    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024
    for key, value in kwargs.items():
        setattr(embedder.embed_query, key, value)
    return embedder


_EMBEDDINGS_ON = {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}


@pytest.mark.asyncio
async def test_fused_recall_long_prompt_skips_or_broaden_when_and_plus_dense_fill_the_limit():
    """For a long prompt the OR rows are noise: with the dense leg filling the list, the
    broaden must not run (judged on real prompts: nDCG@10 0.533 with it, 0.640 without)."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],                                # AND-match: sparse
        [_make_memory_row(id=i) for i in range(1, 4)],           # dense: fills limit=3
    ]

    with patch.dict(os.environ, _EMBEDDINGS_ON):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text=_LONG_PROMPT, sort_by="relevance",
            category=None, limit=3, pool=None, embedder=_embedder(),
        )

    assert not _or_broaden_ran(conn)
    assert {r["id"] for r in out} == {1, 2, 3}


@pytest.mark.asyncio
async def test_fused_recall_short_query_keeps_or_broaden_even_when_dense_fills():
    """Agent searches are keyword lists, and their OR rows are real matches: skipping them
    cost nDCG@10 0.809 -> 0.707 at 4-7 words. Short queries keep the broaden."""
    from claude_memory.api import recall as recall_mod

    lex_conn, pool, events = _hedge_setup(
        [_make_memory_row(id=i) for i in range(1, 4)], dense_delay=0.0
    )
    with patch.dict(os.environ, _EMBEDDINGS_ON):
        out = await recall_mod._fused_recall(
            lex_conn, user_id="u", query_text="hetrixtools uptime monitors", sort_by="relevance",
            category=None, limit=3, pool=pool, embedder=_embedder(),
        )

    assert "or-end" in events
    assert 99 in {r["id"] for r in out}


@pytest.mark.asyncio
async def test_fused_recall_long_prompt_runs_or_broaden_when_the_dense_leg_fails():
    """Embedding outage: the dense leg degrades to [], so the broaden must run exactly as
    it does with embeddings off, or recall loses its fill."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],   # AND-match: sparse
        [_make_memory_row(id=2)],   # OR-broaden
    ]

    with patch.dict(os.environ, _EMBEDDINGS_ON):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text=_LONG_PROMPT, sort_by="relevance",
            category=None, limit=30, pool=pool,
            embedder=_embedder(side_effect=RuntimeError("all onnx providers failed")),
        )

    assert _or_broaden_ran(conn)
    assert [r["id"] for r in out] == [1, 2]


@pytest.mark.asyncio
async def test_fused_recall_long_prompt_runs_or_broaden_when_and_plus_dense_fall_short():
    """A dense leg that returns fewer rows than needed (a caller who can read little of the
    store, or a large limit) leaves the list short, so the broaden still fills it."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],                            # AND-match
        [_make_memory_row(id=1), _make_memory_row(id=2)],    # dense: overlaps, 2 distinct
        [_make_memory_row(id=3)],                            # OR-broaden
    ]

    with patch.dict(os.environ, _EMBEDDINGS_ON):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text=_LONG_PROMPT, sort_by="relevance",
            category=None, limit=3, pool=None, embedder=_embedder(),
        )

    assert _or_broaden_ran(conn)
    assert {r["id"] for r in out} == {1, 2, 3}


def _hedge_setup(dense_rows, dense_delay):
    """A lexical conn (AND, then the OR-broaden) and a pooled dense conn whose search
    takes `dense_delay` seconds. Records when the broaden started relative to dense."""
    events: list[str] = []
    lex_conn = AsyncMock()
    dense_conn = _with_transaction(AsyncMock())

    async def lexical_fetch(sql, *_args):
        if ", to_tsquery('english'" in sql:
            events.append("or-start")
            await asyncio.sleep(0.05)
            events.append("or-end")
            return [_make_memory_row(id=99)]
        return [_make_memory_row(id=1)]

    async def dense_fetch(*_args):
        await asyncio.sleep(dense_delay)
        events.append("dense-end")
        if isinstance(dense_rows, BaseException):
            raise dense_rows
        return dense_rows

    lex_conn.fetch.side_effect = lexical_fetch
    dense_conn.fetch.side_effect = dense_fetch
    pool = MagicMock()
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=dense_conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm
    return lex_conn, pool, events


@pytest.mark.asyncio
async def test_fused_recall_hedges_the_broaden_when_the_dense_leg_hangs_then_fails():
    """An outage that hangs before failing must not hold the broaden back past the hedge:
    the broaden starts while the dense leg is still in flight, and its rows are served."""
    from claude_memory.api import recall as recall_mod

    lex_conn, pool, events = _hedge_setup(RuntimeError("pool exhausted"), dense_delay=0.3)
    with patch.dict(os.environ, _EMBEDDINGS_ON), patch.object(recall_mod, "_OR_HEDGE_S", 0.02):
        out = await recall_mod._fused_recall(
            lex_conn, user_id="u", query_text=_LONG_PROMPT, sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=_embedder(),
        )

    assert events.index("or-end") < events.index("dense-end")
    assert {r["id"] for r in out} == {1, 99}


@pytest.mark.asyncio
async def test_fused_recall_cancels_a_hedged_broaden_once_the_dense_leg_fills():
    """A slow but healthy dense leg that fills the list makes a hedged broaden unnecessary:
    it is cancelled and its rows are not served."""
    from claude_memory.api import recall as recall_mod

    dense_rows = [_make_memory_row(id=i) for i in range(1, 4)]
    lex_conn, pool, events = _hedge_setup(dense_rows, dense_delay=0.03)
    with patch.dict(os.environ, _EMBEDDINGS_ON), patch.object(recall_mod, "_OR_HEDGE_S", 0.01):
        out = await recall_mod._fused_recall(
            lex_conn, user_id="u", query_text=_LONG_PROMPT, sort_by="relevance",
            category=None, limit=3, pool=pool, embedder=_embedder(),
        )

    assert "or-start" in events and "or-end" not in events
    assert {r["id"] for r in out} == {1, 2, 3}


@pytest.mark.asyncio
async def test_fused_recall_embeddings_on_dense_leg_reranks_with_post_fusion_importance():
    """challenger must_fix: with embeddings ON, the dense leg joins the SHARED fused pool
    (weighted RRF), and importance is a POST-fusion MULTIPLIER (not a fused leg).

    Lexical ranks A>B; dense ranks B>A. With equal leg weights the RRF tie is broken by
    the importance multiplier: B has higher importance, so B sorts first.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    row_a = _make_memory_row(id=1, content="A", importance=0.1)
    row_b = _make_memory_row(id=2, content="B", importance=0.9)
    # fetch is called twice: lexical leg, then dense leg.
    conn.fetch.side_effect = [
        [row_a, row_b],   # lexical: A (rank 1) > B (rank 2)
        [row_b, row_a],   # dense:   B (rank 1) > A (rank 2)
    ]

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text="q", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    # A dense leg ran (HNSW cosine <=>) and the query was embedded once.
    embedder.embed_query.assert_called_once()
    dense_sql = conn.fetch.call_args_list[1].args[0]
    assert "<=>" in dense_sql
    assert "embedding IS NOT NULL" in dense_sql
    # Symmetric RRF ranks tie A and B; the post-fusion importance multiplier
    # (0.7 + 0.3*importance) breaks it toward B (0.9 > 0.1).
    assert [r["id"] for r in out] == [2, 1]


@pytest.mark.asyncio
async def test_fused_recall_dense_leg_excludes_sensitive_rows():
    """challenger / ADR-0003: sensitive rows are NEVER in the dense leg — the dense CTE
    filters ``embedding IS NOT NULL`` and sensitive rows have a NULL embedding, so they
    can only ever reach results via the lexical leg.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    sensitive = _make_memory_row(id=9, content="[REDACTED]", is_sensitive=True, importance=0.5)
    conn.fetch.side_effect = [
        [sensitive],  # lexical leg can surface a sensitive row
        [],           # dense leg returns nothing (sensitive rows have NULL embedding)
    ]

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text="secret", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    dense_sql = conn.fetch.call_args_list[1].args[0]
    assert "embedding IS NOT NULL" in dense_sql
    # The sensitive row still appears (via lexical), but only because the dense leg
    # never returned it.
    assert [r["id"] for r in out] == [9]


@pytest.mark.asyncio
async def test_fused_recall_degrades_to_lexical_when_embed_query_raises():
    """Read-path degradation safety: with embeddings ON, if the embed backend is
    down/raising (Voyage 5xx/timeout, sentence-transformers ImportError or model-load
    failure), the dense leg must be swallowed and recall returns the lexical rows
    ALREADY in hand — never 500. Mirrors the write-side _embed_and_persist try/except.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    lexical = [_make_memory_row(id=1, rank=0.9), _make_memory_row(id=2, rank=0.1)]
    # Only the lexical leg should ever hit the DB; the dense leg dies in embed_query.
    conn.fetch.return_value = lexical

    embedder = MagicMock()
    embedder.embed_query.side_effect = RuntimeError("voyage 503 / model load failed")

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text="q", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    # The embed was attempted, but the failure degraded to lexical-only (no 500).
    embedder.embed_query.assert_called_once()
    # No dense SQL ran — the embed died before _dense_recall could query.
    assert conn.fetch.call_count == 1
    # _fuse(lexical, []) reduces to lexical order, so the rows come back as fetched.
    assert [r["id"] for r in out] == [1, 2]


@pytest.mark.asyncio
async def test_fused_recall_degrades_to_lexical_when_dense_sql_raises():
    """Read-path degradation safety (full dense leg): even if embed_query succeeds but the
    dense ANN query itself raises (e.g. pgvector/HNSW unavailable, halfvec cast error), the
    whole dense leg is swallowed and recall returns the lexical rows already in hand.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    lexical = [_make_memory_row(id=3, rank=0.8)]
    conn.fetch.side_effect = [
        lexical,                                  # lexical leg succeeds
        RuntimeError("operator <=> does not exist: halfvec"),  # dense leg query fails
    ]

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            conn, user_id="u", query_text="q", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    # Lexical + a (failed) dense attempt both hit fetch, but recall still succeeds lexically.
    assert conn.fetch.call_count == 2
    assert [r["id"] for r in out] == [3]


@pytest.mark.asyncio
async def test_fused_recall_runs_embed_query_off_the_event_loop():
    """embed_query is a blocking call (network for Voyage, model load+inference for bge),
    so it must run OFF the event loop via asyncio.to_thread — never inline — so a hung
    hosted API or a slow local model cannot stall the recall event loop.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = [[_make_memory_row(id=1)], []]

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}), \
         patch.object(recall_mod.asyncio, "to_thread", wraps=recall_mod.asyncio.to_thread) as to_thread:
        await recall_mod._fused_recall(
            conn, user_id="u", query_text="q", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    # The blocking embed went through asyncio.to_thread, not a direct inline call.
    to_thread.assert_called_once()
    assert to_thread.call_args.args[0] is embedder.embed_query


@pytest.mark.asyncio
async def test_fused_recall_runs_dense_leg_concurrently_on_its_own_connection():
    """With a pool, the dense leg runs on a second pooled connection WHILE the lexical leg
    is in flight, so a recall costs max(lexical, embed+dense) rather than their sum.

    The lexical fetch blocks until the dense fetch has started: a sequential
    implementation never reaches the dense fetch and the wait times out.
    """
    from claude_memory.api import recall as recall_mod

    dense_started = asyncio.Event()
    lex_conn = AsyncMock()
    dense_conn = _with_transaction(AsyncMock())

    async def lexical_fetch(*_args):
        await asyncio.wait_for(dense_started.wait(), timeout=2)
        return [_make_memory_row(id=1)]

    async def dense_fetch(*_args):
        dense_started.set()
        return [_make_memory_row(id=2)]

    lex_conn.fetch.side_effect = lexical_fetch
    dense_conn.fetch.side_effect = dense_fetch
    pool = MagicMock()
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=dense_conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm

    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        out = await recall_mod._fused_recall(
            lex_conn, user_id="u", query_text="q", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    assert "<=>" in dense_conn.fetch.call_args.args[0]
    assert all("<=>" not in c.args[0] for c in lex_conn.fetch.call_args_list)
    assert {r["id"] for r in out} == {1, 2}


@pytest.mark.asyncio
async def test_fused_recall_lexical_failure_still_raises_with_concurrent_dense_leg():
    """Running the legs concurrently must not swallow a LEXICAL failure: that one still
    surfaces (the endpoint counts it in memory_recall_errors_total), unlike the dense
    leg, which degrades."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = RuntimeError("lexical query failed")
    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        with pytest.raises(RuntimeError, match="lexical query failed"):
            await recall_mod._fused_recall(
                conn, user_id="u", query_text="q", sort_by="relevance",
                category=None, limit=30, pool=pool, embedder=embedder,
            )


@pytest.mark.asyncio
async def test_schedule_embedding_flag_off_is_noop():
    """schedule_embedding returns None and schedules nothing when the flag is off."""
    from claude_memory.api import recall as recall_mod

    pool, _ = _mock_conn()
    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": ""}):
        task = recall_mod.schedule_embedding(pool, 1, "content", is_sensitive=False)
    assert task is None


@pytest.mark.asyncio
async def test_schedule_embedding_skips_sensitive_rows():
    """challenger / ADR-0003: sensitive rows are NEVER embedded, even with the flag on."""
    from claude_memory.api import recall as recall_mod

    pool, _ = _mock_conn()
    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1"}):
        task = recall_mod.schedule_embedding(pool, 1, "secret", is_sensitive=True)
    assert task is None


@pytest.mark.asyncio
async def test_schedule_embedding_does_not_block_and_persists_off_hot_path():
    """(e) store triggers async embed WITHOUT blocking: schedule_embedding returns a
    pending task immediately (the caller never awaits it), and the task later embeds and
    UPDATEs memories.embedding using its OWN pool connection.
    """
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()

    embedder = MagicMock()
    embedder.embed_document.return_value = [0.5] * 1024

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1"}), \
         patch.object(recall_mod, "select_embedder", return_value=embedder):
        task = recall_mod.schedule_embedding(pool, 42, "embed me", is_sensitive=False)
        # Returned immediately as a not-yet-awaited task — the store response is not blocked.
        assert task is not None
        assert not task.done()
        await task  # drive the off-hot-path work to completion

    embedder.embed_document.assert_called_once_with("embed me", is_sensitive=False)
    # It UPDATEd the embedding column for the right row, via its own acquired connection.
    update_calls = [c for c in conn.execute.call_args_list if "embedding" in c.args[0].lower()]
    assert update_calls, "embed task must UPDATE memories.embedding"
    assert "UPDATE memories SET embedding" in update_calls[0].args[0]
    assert update_calls[0].args[2] == 42  # memory_id is the WHERE id param


# ─── Both REST entry points wire through the shared helpers (no drift, S8) ────


@pytest.mark.asyncio
async def test_rest_recall_delegates_to_shared_fused_recall(client):
    """(f) REST recall_memories must retrieve via the shared _fused_recall helper."""
    ac, conn, app_mod = client
    conn.fetch.return_value = []  # the ADR-0007 links batch after retrieval
    captured = {}

    async def fake_fused(conn_arg, **kwargs):
        captured.update(kwargs)
        return [_make_memory_row(id=1, content="from helper", owner="testuser", shared_by=None)]

    with patch("claude_memory.api.app._fused_recall", side_effect=fake_fused) as mock_fused:
        async with ac:
            resp = await ac.post(
                "/api/memories/recall",
                json={"context": "hello world", "limit": 7},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200
    assert resp.json()["memories"][0]["content"] == "from helper"
    mock_fused.assert_called_once()
    # The endpoint passes through the user's query + limit to the shared helper.
    assert captured["query_text"] == "hello world"
    assert captured["limit"] == 7
    assert captured["user_id"] == "testuser"


@pytest.mark.asyncio
async def test_rest_store_schedules_embed_on_write(client):
    """(e/f) REST store_memory must call the shared schedule_embedding after the INSERT."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=55, category="facts", importance=0.5)

    with patch("claude_memory.api.app.schedule_embedding") as mock_sched:
        async with ac:
            resp = await ac.post(
                "/api/memories",
                json={"content": "remember this", "category": "facts"},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200
    mock_sched.assert_called_once()
    args, kwargs = mock_sched.call_args
    # schedule_embedding(pool, memory_id, content, is_sensitive=...)
    assert args[1] == 55
    assert args[2] == "remember this"
    assert kwargs["is_sensitive"] is False


@pytest.mark.asyncio
async def test_rest_store_sensitive_memory_is_not_embedded(client):
    """(c) A sensitive store passes is_sensitive=True to schedule_embedding (which then
    refuses to embed) — the dense path never sees sensitive content."""
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=56, category="facts", importance=0.5)

    with patch("claude_memory.api.app.schedule_embedding") as mock_sched:
        async with ac:
            resp = await ac.post(
                "/api/memories",
                json={"content": "token sk-secret", "force_sensitive": True},
                headers={"Authorization": "Bearer test-key"},
            )

    assert resp.status_code == 200
    mock_sched.assert_called_once()
    assert mock_sched.call_args.kwargs["is_sensitive"] is True


# ─── FastMCP write/read parity with REST (ADR-0007 follow-through) ───────────
#
# The FastMCP mount is a real write/read surface: it must enforce the same
# 1,400-char bound as REST (no server-side chopping — the retired _split_content
# produced the part-N-of-M fragment pollution) and serve the same link
# semantics on recall.


def _mcp_fn(tool):
    """FastMCP's @tool() may wrap the fn; unwrap for direct invocation."""
    return getattr(tool, "fn", tool)


@pytest.mark.asyncio
async def test_mcp_store_rejects_over_bound_no_chop(client):
    from claude_memory.api.models import CONTENT_BOUND_MESSAGE

    ac, conn, app_mod = client
    app_mod._current_user.set("testuser")

    pool = MagicMock()
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm

    with patch.object(app_mod, "get_pool", AsyncMock(return_value=pool)):
        result = json.loads(await _mcp_fn(app_mod.memory_store)(content="x" * 1401))

    assert result == {"error": CONTENT_BOUND_MESSAGE}
    conn.fetchrow.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_store_600_chars_is_one_memory_no_part_tags(client):
    ac, conn, app_mod = client
    app_mod._current_user.set("testuser")

    pool = MagicMock()
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm
    conn.fetchrow.return_value = _make_memory_row(id=7)

    content = "y" * 600  # over the RETIRED 500-char chop threshold, under the 1,400 bound
    with patch.object(app_mod, "get_pool", AsyncMock(return_value=pool)), \
         patch.object(app_mod, "schedule_embedding") as mock_sched:
        result = json.loads(await _mcp_fn(app_mod.memory_store)(content=content, tags="t1"))

    assert result.get("id") == 7
    assert "ids" not in result and "parts" not in result
    assert conn.fetchrow.call_count == 1
    insert_args = conn.fetchrow.call_args.args
    assert content in insert_args          # stored verbatim, unchopped
    assert all("part-" not in str(a) for a in insert_args)  # no part-N-of-M tags
    mock_sched.assert_called_once()


@pytest.mark.asyncio
async def test_mcp_recall_serves_link_semantics_like_rest(client):
    ac, conn, app_mod = client
    app_mod._current_user.set("testuser")

    pool = MagicMock()
    acm = MagicMock()
    acm.__aenter__ = AsyncMock(return_value=conn)
    acm.__aexit__ = AsyncMock(return_value=False)
    pool.acquire.return_value = acm

    row = _make_memory_row(id=1)
    linked_item = {
        "row": row,
        "links": [{"type": "see-also", "dir": "out", "id": 9}],
        "redirected_from": 4,
        "attached_via": None,
    }
    with patch.object(app_mod, "get_pool", AsyncMock(return_value=pool)), \
         patch.object(app_mod, "_fused_recall", AsyncMock(return_value=[row])) as mock_fused, \
         patch.object(app_mod, "apply_link_semantics", AsyncMock(return_value=[linked_item])) as mock_links:
        result = json.loads(await _mcp_fn(app_mod.memory_recall)(context="anything"))

    mock_fused.assert_awaited_once()
    mock_links.assert_awaited_once()
    entry = result["memories"][0]
    assert entry["links"] == [{"type": "see-also", "dir": "out", "id": 9}]
    assert entry["redirected_from"] == 4
    assert "attached_via" not in entry


# ─── Prometheus metrics (observability for "is memory working better?") ──────


def _sample(name, labels=None):
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


@pytest.mark.asyncio
async def test_metrics_endpoint_exposition_and_gauges(client):
    ac, conn, app_mod = client
    conn.fetchval = AsyncMock(side_effect=[7, 8700])  # pending, total
    async with ac:
        resp = await ac.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    for name in (
        "memory_recall_requests_total",
        "memory_recall_seconds",
        "memory_link_redirects_total",
        "memory_embed_write_total",
        "memory_embeddings_pending",
    ):
        assert name in body
    assert 'memory_embeddings_pending 7.0' in body
    assert 'memory_entries_total 8700.0' in body


@pytest.mark.asyncio
async def test_store_and_recall_increment_counters(client):
    ac, conn, app_mod = client
    conn.fetchrow.return_value = _make_memory_row(id=41)
    conn.fetch.side_effect = [
        [_make_memory_row(id=41)],  # lexical AND-match (sparse -> OR-broaden fires)
        [_make_memory_row(id=41)],  # OR-broaden result
        [],  # memory_links batch (no links)
    ]
    before_store = _sample("memory_store_total", {"surface": "rest", "outcome": "ok"})
    before_recall = _sample(
        "memory_recall_requests_total", {"surface": "rest", "sort": "relevance"}
    )
    async with ac:
        r1 = await ac.post(
            "/api/memories",
            json={"content": "metrics probe", "category": "facts"},
            headers={"Authorization": "Bearer test-key"},
        )
        r2 = await ac.post(
            "/api/memories/recall",
            json={"context": "metrics probe", "limit": 5},
            headers={"Authorization": "Bearer test-key"},
        )
    assert r1.status_code == 200 and r2.status_code == 200
    assert _sample("memory_store_total", {"surface": "rest", "outcome": "ok"}) == before_store + 1
    assert (
        _sample("memory_recall_requests_total", {"surface": "rest", "sort": "relevance"})
        == before_recall + 1
    )


@pytest.mark.asyncio
async def test_fused_recall_times_each_leg():
    """Every recall leg that runs lands in memory_recall_leg_seconds under its own label,
    so a slow recall can be attributed to the leg that made it slow."""
    from claude_memory.api import recall as recall_mod

    pool, conn = _mock_conn()
    conn.fetch.side_effect = [
        [_make_memory_row(id=1)],  # AND-match: sparse -> OR-broaden fires
        [_make_memory_row(id=2)],  # OR-broaden
        [_make_memory_row(id=3)],  # dense
    ]
    embedder = MagicMock()
    embedder.embed_query.return_value = [0.0] * 1024
    legs = ("and", "or", "embed", "dense")
    before = {leg: _sample("memory_recall_leg_seconds_count", {"leg": leg}) for leg in legs}

    with patch.dict(os.environ, {"MEMORY_EMBEDDINGS_ENABLED": "1", "MEMORY_GRAPH_ENABLED": ""}):
        await recall_mod._fused_recall(
            conn, user_id="u", query_text="two words", sort_by="relevance",
            category=None, limit=30, pool=pool, embedder=embedder,
        )

    for leg in legs:
        assert _sample("memory_recall_leg_seconds_count", {"leg": leg}) == before[leg] + 1, leg


@pytest.mark.asyncio
async def test_rest_recall_times_pool_acquire_and_link_semantics(client):
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [_make_memory_row(id=41)],  # lexical AND-match (sparse -> OR-broaden fires)
        [_make_memory_row(id=41)],  # OR-broaden result
        [],  # memory_links batch (no links)
    ]
    before = {
        leg: _sample("memory_recall_leg_seconds_count", {"leg": leg})
        for leg in ("acquire", "links")
    }
    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "metrics probe", "limit": 5},
            headers={"Authorization": "Bearer test-key"},
        )
    assert resp.status_code == 200
    for leg in ("acquire", "links"):
        assert _sample("memory_recall_leg_seconds_count", {"leg": leg}) == before[leg] + 1, leg


@pytest.mark.asyncio
async def test_bound_reject_increments_counter(client):
    ac, conn, app_mod = client
    before = _sample("memory_bound_rejects_total", {"surface": "rest"})
    async with ac:
        resp = await ac.post(
            "/api/memories",
            json={"content": "x" * 1401, "category": "facts"},
            headers={"Authorization": "Bearer test-key"},
        )
    assert resp.status_code == 422
    assert _sample("memory_bound_rejects_total", {"surface": "rest"}) == before + 1


@pytest.mark.asyncio
async def test_link_create_increments_counter(client):
    ac, conn, app_mod = client
    # permission checks for both ends, then the INSERT RETURNING row
    with patch(
        "claude_memory.api.app.check_memory_permission",
        AsyncMock(return_value=(True, "testuser")),
    ):
        conn.fetch.return_value = []  # supersedes cycle walk: no outgoing edges
        conn.fetchrow.return_value = MockRow(
            {"id": 99, "created_at": datetime(2026, 7, 11, tzinfo=timezone.utc)}
        )
        before = _sample("memory_links_created_total", {"link_type": "see-also"})
        async with ac:
            resp = await ac.post(
                "/api/memories/1/links",
                json={"target_id": 2, "link_type": "see-also"},
                headers={"Authorization": "Bearer test-key"},
            )
    assert resp.status_code == 200
    assert _sample("memory_links_created_total", {"link_type": "see-also"}) == before + 1


# ── OR-broaden cost (2026-09-01) ─────────────────────────────────────────────
# EXPLAIN ANALYZE on the live store showed the broaden was a SEQUENTIAL SCAN
# computing ts_rank on all ~11k rows — 536ms of a 548ms query — because a long
# prompt ORs enough terms to match 95% of the corpus, at which point a seq scan
# genuinely is cheaper than the GIN index. Two changes cut that without altering
# a single returned row:
#
#   * the rank floor moved out of the WHERE clause. Ordering by rank DESC and
#     taking the top N, then dropping sub-floor rows in Python, is EXACTLY
#     equivalent: if >=N rows clear the floor the top N all clear it, and if
#     fewer do, the Python filter removes the same rows the SQL predicate would.
#     Postgres had been evaluating ts_rank twice per row, once to filter and
#     once to sort.
#   * duplicate tokens are dropped. `a | a` is the same tsquery as `a`, so this
#     one is free by construction.
#
# Measured over the 25 real prompts (of 40 sampled) carrying >=20 terms:
# 135.1ms -> 84.3ms mean, identical top-10 on 25 of 25. The worst prompt, at
# 124 terms, went 416ms -> 287ms.


@pytest.mark.asyncio
async def test_or_broaden_sql_has_no_rank_floor_predicate(client):
    """The floor must NOT be a WHERE predicate — that is the double ts_rank."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [],                          # AND-match: sparse -> OR-broaden fires
        [_make_memory_row(id=2)],    # OR-broaden result
        [],                          # memory_links batch
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "two words"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    or_sql = conn.fetch.call_args_list[1].args[0]
    assert "ts_rank(search_vector, query) DESC" in or_sql, "still ordered by relevance"
    assert "ts_rank(search_vector, query) >" not in or_sql, (
        "the rank floor must not be a WHERE predicate — Postgres then evaluates "
        "ts_rank once to filter and again to sort, over a full sequential scan"
    )


@pytest.mark.asyncio
async def test_or_broaden_still_drops_sub_floor_rows(client):
    """Moving the floor must not stop it being enforced."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [],  # AND-match: sparse -> OR-broaden fires
        [    # OR-broaden: one relevant row, one sharing only a stray word
            _make_memory_row(id=2, rank=0.4),
            _make_memory_row(id=3, rank=0.0001),
        ],
        [],  # memory_links batch
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "two words"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["memories"]]
    assert ids == [2], "the sub-floor row must still be dropped, just in Python"


@pytest.mark.asyncio
async def test_or_broaden_dedupes_repeated_tokens(client):
    """`a | a | b` is the same tsquery as `a | b`, and costs less to run."""
    ac, conn, app_mod = client
    conn.fetch.side_effect = [
        [],  # AND-match: sparse -> OR-broaden fires
        [],  # OR-broaden
    ]

    async with ac:
        resp = await ac.post(
            "/api/memories/recall",
            json={"context": "recall recall latency Recall"},
            headers={"Authorization": "Bearer test-key"},
        )

    assert resp.status_code == 200
    assert conn.fetch.call_args_list[1].args[2] == "recall | latency", (
        "repeated tokens must collapse, case-insensitively, keeping first-seen order"
    )
