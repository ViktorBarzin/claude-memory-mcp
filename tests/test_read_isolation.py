"""Read isolation (specs/001-read-isolation) against a real Postgres.

Every read surface is called as several viewers over one seeded store, and each test
asserts the exact set of memory ids that viewer may see. A mock connection cannot prove
this: the rule lives in SQL, so the SQL has to run. Same Postgres source as the migration
tests (``MEMORY_TEST_DATABASE_URL`` or a disposable Docker container); the module skips
when neither is available.

Viewers: wizard and muse are in ``admin``; ivan is in ``shop``; emo has one tag share;
nobody has nothing.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from tests.test_migration_005 import _alembic_to, psycopg2
from tests.test_migration_006 import pg_url  # noqa: F401 - shared module fixture

asyncpg = pytest.importorskip("asyncpg")

GROUPS = {"admin": ["wizard", "muse"], "shop": ["ivan"]}
DIM = 1024
#: Wizard rows packed around the probe vector, more than HNSW's default candidate list
#: (ef_search 40) and the dense limit (50), so a post-filtered scan finds none of ivan's.
FILLER_ROWS = 120


def _vec(*pairs: tuple[int, float]) -> str:
    v = [0.0] * DIM
    for i, x in pairs:
        v[i] = x
    norm = math.sqrt(sum(x * x for x in v))
    return "[" + ",".join(f"{x / norm:.6f}" for x in v) + "]"


PROBE = _vec((0, 1.0))


def _near_probe(seed: int, spread: float) -> str:
    """A vector around PROBE, scattered over all dimensions like a real embedding.

    Points that are near copies of each other give HNSW a badly connected graph, and a
    scan then cannot reach a far-away row at all, which tests the data rather than the
    scan.
    """
    rng = random.Random(seed)
    return _vec((0, 1.0), *((i, rng.gauss(0.0, spread)) for i in range(1, DIM)))


@dataclass(frozen=True)
class Store:
    dsn: str
    ids: dict[str, int]
    filler: frozenset[int]

    def all_ids(self) -> set[int]:
        return set(self.ids.values()) | set(self.filler)


def _insert(cur: Any, owner: str, content: str, category: str, tags: str, embedding: str | None) -> int:
    cur.execute(
        "INSERT INTO memories (user_id, content, category, tags, importance, embedding)"
        " VALUES (%s, %s, %s, %s, 0.5, %s::halfvec) RETURNING id",
        (owner, content, category, tags, embedding),
    )
    return int(cur.fetchone()[0])


@pytest.fixture(scope="module")
def store(pg_url: str) -> Iterator[Store]:  # noqa: F811
    conn = psycopg2.connect(pg_url)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS public CASCADE")
        cur.execute("CREATE SCHEMA public")
    conn.close()
    _alembic_to("head", pg_url)

    conn = psycopg2.connect(pg_url)
    conn.autocommit = True
    ids: dict[str, int] = {}
    with conn.cursor() as cur:
        ids["W1"] = _insert(cur, "wizard", "kubernetes node drain runbook", "facts", "k8s,runbook", None)
        ids["W2"] = _insert(cur, "wizard", "pension net worth plan", "people", "finance", _vec((0, 1.0), (2, 0.05)))
        ids["W3"] = _insert(cur, "wizard", "shop supplier inventory list", "projects", "shopstock", None)
        ids["E1"] = _insert(cur, "emo", "vermont device config", "preferences", "vermont", None)
        ids["I1"] = _insert(cur, "ivan", "gradina opening hours", "facts", "garden", _near_probe(-1, 0.1))
        ids["I2"] = _insert(cur, "ivan", "gradina delivery days", "facts", "garden", None)
        filler = frozenset(
            _insert(cur, "wizard", f"filler entry {n}", "facts", "filler", _near_probe(n, 0.01))
            for n in range(FILLER_ROWS)
        )
        cur.execute(
            "INSERT INTO memory_shares (memory_id, owner_id, shared_with, permission)"
            " VALUES (%s, 'wizard', 'group:shop', 'write')",
            (ids["W3"],),
        )
        cur.execute(
            "INSERT INTO tag_shares (owner_id, tag, shared_with, permission) VALUES ('wizard', 'k8s', 'emo', 'read')"
        )
        # ivan's own links, made while he could read the targets. Hidden W2 supersedes
        # both I1 and I2; I1 is resolved by three hidden rows and then by visible W3. One
        # statement gives the edges one created_at, so id order is the attach order.
        cur.execute(
            "INSERT INTO memory_links (user_id, src_id, dst_id, link_type) VALUES"
            " ('ivan', %(W2)s, %(I1)s, 'supersedes'), ('ivan', %(W2)s, %(I2)s, 'supersedes'),"
            " ('ivan', %(I1)s, %(E1)s, 'resolved-by'), ('ivan', %(I1)s, %(W1)s, 'resolved-by'),"
            " ('ivan', %(I1)s, %(W2)s, 'resolved-by'), ('ivan', %(I1)s, %(W3)s, 'resolved-by')",
            ids,
        )
    conn.close()
    yield Store(dsn=pg_url, ids=ids, filler=filler)


@dataclass
class Api:
    client: AsyncClient
    app_mod: Any
    as_user: dict[str, str]

    async def get(self, user: str, path: str) -> Any:
        self.as_user["id"] = user
        return await self.client.get(path, headers={"Authorization": "Bearer x"})

    async def post(self, user: str, path: str, body: dict[str, Any]) -> Any:
        self.as_user["id"] = user
        return await self.client.post(path, json=body, headers={"Authorization": "Bearer x"})

    async def put(self, user: str, path: str, body: dict[str, Any]) -> Any:
        self.as_user["id"] = user
        return await self.client.put(path, json=body, headers={"Authorization": "Bearer x"})

    async def delete(self, user: str, path: str) -> Any:
        self.as_user["id"] = user
        return await self.client.delete(path, headers={"Authorization": "Bearer x"})


@pytest_asyncio.fixture
async def api(store: Store, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Api]:
    import claude_memory.api.app as app_mod
    import claude_memory.api.auth as auth_mod
    import claude_memory.api.database as db_mod
    import claude_memory.api.visibility as visibility

    monkeypatch.setattr(visibility, "GROUP_MEMBERS", visibility.parse_groups(json.dumps(GROUPS))[0])
    monkeypatch.setenv("MEMORY_EMBEDDINGS_ENABLED", "0")
    pool = await asyncpg.create_pool(store.dsn, min_size=1, max_size=4)
    monkeypatch.setattr(db_mod, "pool", pool)

    as_user = {"id": "nobody"}

    async def current_user(authorization: str = "") -> Any:
        return auth_mod.AuthUser(user_id=as_user["id"])

    app_mod.app.dependency_overrides[auth_mod.get_current_user] = current_user
    try:
        async with AsyncClient(transport=ASGITransport(app=app_mod.app), base_url="http://test") as client:
            yield Api(client=client, app_mod=app_mod, as_user=as_user)
    finally:
        app_mod.app.dependency_overrides.pop(auth_mod.get_current_user, None)
        await pool.close()


def _visible(store: Store, user: str) -> set[int]:
    i = store.ids
    return {
        "wizard": store.all_ids(),
        "muse": store.all_ids(),
        "ivan": {i["I1"], i["I2"], i["W3"]},
        "emo": {i["E1"], i["W1"]},
        "nobody": set(),
    }[user]


VIEWERS = ["wizard", "muse", "ivan", "emo", "nobody"]
BROAD_QUERY = "kubernetes pension supplier vermont gradina filler"


@pytest.mark.asyncio
@pytest.mark.parametrize("user", VIEWERS)
async def test_read_own_and_shared_list_shows_only_visible_rows(api: Api, store: Store, user: str) -> None:
    """read.own-and-shared: list returns own, shared and group-shared rows, and its total agrees."""
    resp = await api.get(user, "/api/memories?limit=100000")
    assert resp.status_code == 200
    body = resp.json()
    assert {m["id"] for m in body["memories"]} == _visible(store, user)
    assert body["total"] == len(_visible(store, user))


@pytest.mark.asyncio
@pytest.mark.parametrize("user", VIEWERS)
async def test_read_every_surface_recall_shows_only_visible_rows(api: Api, store: Store, user: str) -> None:
    """read.every-surface: REST recall, both lexical legs and link post-processing included."""
    resp = await api.post(user, "/api/memories/recall", {"context": BROAD_QUERY, "limit": 200})
    assert resp.status_code == 200
    served = {m["id"] for m in resp.json()["memories"]}
    assert served <= _visible(store, user)
    if user in ("ivan", "emo"):
        assert served == _visible(store, user)


@pytest.mark.asyncio
async def test_read_every_surface_recall_does_not_follow_links_into_hidden_rows(api: Api, store: Store) -> None:
    """read.every-surface: a supersedes head or resolved-by target ivan cannot read is not served."""
    resp = await api.post("ivan", "/api/memories/recall", {"context": "gradina opening hours"})
    served = {m["id"] for m in resp.json()["memories"]}
    assert store.ids["I1"] in served
    assert not served & {store.ids["W2"], store.ids["E1"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("user", VIEWERS)
async def test_read_every_surface_mcp_list_and_recall(api: Api, store: Store, user: str) -> None:
    """read.every-surface: the MCP list and recall tools follow the same rule."""
    api.app_mod._current_user.set(user)
    listed = {m["id"] for m in json.loads(await api.app_mod.memory_list())["memories"]}
    assert listed == _visible(store, user)
    recalled = json.loads(await api.app_mod.memory_recall(context=BROAD_QUERY, limit=200))["memories"]
    assert {m["id"] for m in recalled} <= _visible(store, user)


@pytest.mark.asyncio
async def test_read_every_surface_tags_and_categories(api: Api, store: Store) -> None:
    """read.every-surface: tags and categories come only from rows the caller can read."""
    tags = {t["tag"] for t in (await api.get("ivan", "/api/tags")).json()["tags"]}
    assert tags == {"garden", "shopstock"}
    categories = set((await api.get("ivan", "/api/categories")).json()["categories"])
    assert categories == {"facts", "projects"}
    assert (await api.get("nobody", "/api/tags")).json()["tags"] == []
    assert "people" in set((await api.get("muse", "/api/categories")).json()["categories"])


@pytest.mark.asyncio
async def test_read_every_surface_link_creation_needs_read_on_both_ends(api: Api, store: Store) -> None:
    """read.every-surface: the link read check refuses a target the caller cannot read."""
    i = store.ids
    refused = await api.post("ivan", f"/api/memories/{i['I1']}/links", {"target_id": i["W2"], "link_type": "see-also"})
    assert refused.status_code == 404
    allowed = await api.post("ivan", f"/api/memories/{i['I1']}/links", {"target_id": i["W3"], "link_type": "see-also"})
    assert allowed.status_code == 200
    await api.delete("ivan", f"/api/memories/{i['I1']}/links/{i['W3']}/see-also")


@pytest.mark.asyncio
async def test_read_every_surface_links_follow_only_readable_rows(api: Api, store: Store) -> None:
    """read.every-surface: hidden link ends are neither served, counted, nor listed."""
    i = store.ids
    hidden = {i["W1"], i["W2"], i["E1"]}
    resp = await api.post("ivan", "/api/memories/recall", {"context": "gradina", "limit": 10})
    memories = resp.json()["memories"]
    served = {m["id"] for m in memories}
    # Both rows superseded by hidden W2 stay, instead of folding into one missing head.
    assert {i["I1"], i["I2"]} <= served
    # Three hidden resolved-by targets do not use up the attach cap of three.
    assert i["W3"] in served
    assert not served & hidden
    for m in memories:
        assert not {link["id"] for link in m.get("links", [])} & hidden
    got = (await api.get("ivan", f"/api/memories/{i['I1']}")).json()
    assert not {e["id"] for e in got["links_in"] + got["links_out"]} & hidden
    assert i["W3"] in {e["id"] for e in got["links_out"]}


@pytest.mark.asyncio
async def test_read_hidden_looks_missing_on_update_delete_and_link(api: Api, store: Store) -> None:
    """read.hidden-looks-missing: writes on a hidden id answer exactly as on a missing id."""
    i, missing = store.ids, 987654321
    for method, path, body in (
        ("put", "/api/memories/{}", {"importance": 0.7}),
        ("delete", "/api/memories/{}", None),
        ("post", "/api/memories/%d/links" % i["I1"], "target"),
    ):
        answers = []
        for target in (i["W2"], missing):
            if method == "put":
                r = await api.put("ivan", path.format(target), body)
            elif method == "delete":
                r = await api.delete("ivan", path.format(target))
            else:
                r = await api.post("ivan", path, {"target_id": target, "link_type": "see-also"})
            answers.append((r.status_code, r.json()))
        hidden_answer, missing_answer = answers
        assert hidden_answer[0] == missing_answer[0], (method, answers)
        if method != "post":
            assert json.dumps(hidden_answer[1]).replace(str(i["W2"]), "ID") == json.dumps(
                missing_answer[1]
            ).replace(str(missing), "ID"), (method, answers)
    # A row the caller CAN read but not write still says so.
    assert (await api.put("emo", f"/api/memories/{i['W1']}", {"importance": 0.7})).status_code == 403
    mcp = json.loads(await _mcp_update(api, "ivan", i["W2"]))
    assert mcp == json.loads(await _mcp_update(api, "ivan", missing))


async def _mcp_update(api: Api, user: str, memory_id: int) -> str:
    api.app_mod._current_user.set(user)
    result: str = await api.app_mod.memory_update(id=memory_id, importance=0.7)
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("user", VIEWERS)
async def test_read_every_surface_mcp_count(api: Api, store: Store, user: str) -> None:
    """read.every-surface: the MCP count tool counts only readable rows."""
    api.app_mod._current_user.set(user)
    assert json.loads(await api.app_mod.memory_count())["count"] == len(_visible(store, user))


@pytest.mark.asyncio
async def test_read_get_hidden_404_matches_a_missing_id(api: Api, store: Store) -> None:
    """read.get-hidden-404: a hidden id answers exactly like an id that does not exist."""
    hidden = await api.get("ivan", f"/api/memories/{store.ids['W2']}")
    missing = await api.get("ivan", "/api/memories/987654321")
    assert hidden.status_code == missing.status_code == 404
    assert hidden.json() == missing.json()
    assert (await api.get("ivan", f"/api/memories/{store.ids['W3']}")).status_code == 200


@pytest.mark.asyncio
async def test_read_admin_group_reads_every_owner(api: Api, store: Store) -> None:
    """read.admin-group: an admin member reads rows of every owner, ivan's and emo's included."""
    for path in (f"/api/memories/{store.ids['I1']}", f"/api/memories/{store.ids['E1']}"):
        assert (await api.get("muse", path)).status_code == 200


def test_read_admin_group_leaves_the_sql_unchanged() -> None:
    """read.admin-group: an admin's queries carry no visibility clause, so results cannot move."""
    from claude_memory.api import visibility

    members = visibility.parse_groups(json.dumps(GROUPS))[0]
    params: list[Any] = ["x"]
    assert visibility.visible_clause(visibility.viewer_for("wizard", members), params) == ""
    assert params == ["x"]
    assert visibility.visible_clause(visibility.viewer_for("ivan", members), params) != ""


@pytest.mark.asyncio
async def test_read_dense_not_starved_for_a_user_with_few_rows(
    api: Api, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    """read.dense-not-starved: dense recall reaches ivan's row past 120 closer hidden ones."""
    import claude_memory.api.recall as recall_mod

    class ProbeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return [float(x) for x in PROBE.strip("[]").split(",")]

    import claude_memory.api.database as db_mod

    monkeypatch.setenv("MEMORY_EMBEDDINGS_ENABLED", "1")
    monkeypatch.setattr(recall_mod, "select_embedder", lambda: ProbeEmbedder())
    # A 125-row table is cheaper to scan in full than through HNSW, and a full scan is
    # exact, so without this the test would pass whether or not the iterative scan runs.
    index_pool = await asyncpg.create_pool(
        store.dsn, min_size=1, max_size=4, server_settings={"enable_seqscan": "off"}
    )
    monkeypatch.setattr(db_mod, "pool", index_pool)
    try:
        resp = await api.post("ivan", "/api/memories/recall", {"context": "zzqx", "limit": 10})
    finally:
        await index_pool.close()
    served = {m["id"] for m in resp.json()["memories"]}
    assert store.ids["I1"] in served
    assert served <= _visible(store, "ivan")


@pytest.mark.asyncio
async def test_share_group_target_reaches_members_and_rejects_unknown_groups(api: Api, store: Store) -> None:
    """share.group-target: a share to group:shop reaches ivan; group:nope is a 400."""
    w2 = store.ids["W2"]
    bad = await api.post("wizard", f"/api/memories/{w2}/share", {"shared_with": "group:nope"})
    assert bad.status_code == 400
    bad_tag = await api.post("wizard", "/api/memories/share-tag", {"tag": "finance", "shared_with": "group:nope"})
    assert bad_tag.status_code == 400

    assert (await api.post("wizard", f"/api/memories/{w2}/share", {"shared_with": "group:shop"})).status_code == 200
    try:
        assert (await api.get("ivan", f"/api/memories/{w2}")).status_code == 200
        shared = (await api.get("ivan", "/api/memories/shared-with-me")).json()["memories"]
        assert w2 in {m["id"] for m in shared}
    finally:
        await api.delete("wizard", f"/api/memories/{w2}/share/group:shop")
    assert (await api.get("ivan", f"/api/memories/{w2}")).status_code == 404


@pytest.mark.asyncio
async def test_share_group_write_lets_a_member_update(api: Api, store: Store) -> None:
    """share.group-write: the write-share to group:shop lets ivan update W3."""
    resp = await api.put("ivan", f"/api/memories/{store.ids['W3']}", {"importance": 0.6})
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_write_unchanged_admin_membership_grants_no_write(api: Api, store: Store) -> None:
    """write.unchanged: muse reads emo's row but cannot update or delete it."""
    e1 = store.ids["E1"]
    assert (await api.put("muse", f"/api/memories/{e1}", {"importance": 0.9})).status_code == 403
    assert (await api.delete("muse", f"/api/memories/{e1}")).status_code in (403, 404)


@pytest.mark.asyncio
async def test_share_typeahead_groups_lists_configured_groups(api: Api) -> None:
    """share.typeahead-groups: /api/users carries the group names."""
    body = (await api.get("ivan", "/api/users")).json()
    assert set(body["groups"]) == {"admin", "shop"}


def test_groups_config_drops_bad_entries_and_keeps_good_ones() -> None:
    """groups.config: bad names and member lists are dropped and reported; the rest load."""
    from claude_memory.api import visibility

    members, problems = visibility.parse_groups(
        json.dumps({"admin": ["wizard"], "Bad Name": ["x"], "shop": "ivan", "ok": ["", 3, "emo"]})
    )
    assert members == {"admin": frozenset({"wizard"}), "ok": frozenset({"emo"})}
    assert len(problems) == 3


@pytest.mark.parametrize("raw", ["not json", "[]", '"admin"'])
def test_groups_config_fails_closed_on_a_malformed_document(raw: str) -> None:
    """groups.config: a document that is not a JSON object yields no groups, so no bypass."""
    from claude_memory.api import visibility

    members, problems = visibility.parse_groups(raw)
    assert members == {}
    assert problems
    assert visibility.viewer_for("wizard", members).reads_all is False


def test_groups_reserved_prefix_rejects_group_named_user_ids() -> None:
    """groups.reserved-prefix: an API_KEYS user id starting with group: is dropped."""
    from claude_memory.api import auth

    key_to_user, _, problems = auth._parse_api_keys(json.dumps({"group:shop": "k1", "ivan": "k2"}))
    assert key_to_user == {"k2": "ivan"}
    assert any("group:" in p for p in problems)

