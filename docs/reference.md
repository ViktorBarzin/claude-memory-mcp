# Reference

Deep reference for Claude Memory MCP. The [README](../README.md) covers what it is, how it works and how to start.

- [Memory model](#memory-model)
- [Search](#search)
- [Background sync engine](#background-sync-engine)
- [Sharing and multi-user setup](#sharing-and-multi-user-setup)
- [Sensitive memories and secrets](#sensitive-memories-and-secrets)
- [Plugin hooks](#plugin-hooks)
- [MCP tools](#mcp-tools)
- [API endpoints](#api-endpoints)
- [Environment variables](#environment-variables)
- [Running the API server](#running-the-api-server)
- [Database migrations](#database-migrations)
- [Development](#development)

## Memory model

A **Memory** is the only stored unit. Its content is **hard-bounded at 1,400 characters** ([ADR-0007](adr/0007-bounded-self-contained-memories-with-typed-links.md)), so a recalled Memory always arrives whole within the recall hook's budget. The API rejects an oversize store or update with HTTP 422; the MCP server, hooks and OpenClaw plugin check the same bound before they write. Knowledge too large for one Memory is split by the writer into several self-contained Memories, never "part N of M" fragments.

Categories: `facts`, `preferences`, `projects`, `people`, `decisions`.

Memories are joined by **typed, directed links** (a closed set of four):

| Link type | Direction | Recall behaviour |
|-----------|-----------|------------------|
| `supersedes` | new to old | The successor is served in place of the old entry whenever the old one would rank |
| `resolved-by` | symptom to current truth | The target is attached when the source ranks |
| `part-of` | detail to hub | One-line pointer in both directions; content fetched on demand |
| `see-also` | related | One-line pointer only |

`GET /api/memories/{id}` returns one entry with its links in both directions. Links are a PostgreSQL and API feature ([ADR-0002](adr/0002-api-postgres-first-sqlite-stays-lexical.md)): they do not sync to the local SQLite cache.

## Search

`memory_recall` takes `context` (the topic) and `expanded_query` (at least 5 related terms that Claude writes). Both are joined into one search string. At store time Claude also writes `expanded_keywords`, which are indexed beside the content, so a later query can match words the content does not contain.

### Local SQLite: FTS5 with BM25

The `memories_fts` FTS5 table indexes `content`, `category`, `tags` and `expanded_keywords` of the `memories` table; insert, update and delete triggers keep it in step. Each query word is quoted and joined with `OR`:

```python
fts_query = " OR ".join(f'"{w}"' for w in all_terms.split() if w)
```

Ranking:

- `sort_by="relevance"` (default): `-bm25(memories_fts) * 0.7 + importance * 0.3`
- `sort_by="importance"`: `-bm25(memories_fts) * 0.4 + importance * 0.6`

If the FTS5 `MATCH` fails (for example on special characters), search falls back to `LIKE %query%` on `content` and `tags`.

### PostgreSQL: weighted tsvector, optional dense leg

The API server keeps a generated `search_vector` column with a GIN index. Fields carry weights: `content` A, `expanded_keywords` B, `tags` C, `category` D. The lexical query is `plainto_tsquery('english', ...)`, so it stems words and drops stop words.

- `sort_by="relevance"` (default): `ts_rank * 0.7 + importance * 0.3`
- `sort_by="importance"`: `ts_rank * 0.4 + importance * 0.6`
- `sort_by="recency"`: `created_at DESC`

`limit` defaults to 30 on the API (maximum 10000). The `plainto_tsquery` match requires every word. When it returns fewer than `limit` rows and the query has more than one word, recall widens to an OR match and keeps only rows with `ts_rank >= 0.01`. With the dense leg on and a query of 20 or more words, that OR match runs only when the AND match and the dense leg together return fewer than `limit` distinct rows, which at the default limit means only when the dense leg fails.

When `MEMORY_EMBEDDINGS_ENABLED=1`, new non-sensitive memories are embedded on write and recall adds a **dense leg**: a pgvector HNSW search over a `halfvec(1024)` column. The lexical and dense result lists are fused with weighted reciprocal rank fusion (k = 60), and importance multiplies the fused score. The embedding backend is chosen by `MEMORY_EMBEDDING_BACKEND` (`onnx`, `voyage` or `bge`). Sensitive memories are never embedded. With the flag off, recall runs the lexical query alone. Code: `src/claude_memory/api/recall.py`, `src/claude_memory/embeddings.py`; decisions: [ADR-0001](adr/0001-pursue-hybrid-retrieval-embeddings-and-concept-graph.md) to [ADR-0006](adr/0006-pgvector-hnsw-halfvec-1024d-embeddings.md).

| | SQLite (FTS5) | PostgreSQL |
|---|---|---|
| Stemming and stop words | No | Yes (`english` config) |
| Ranking | BM25 | `ts_rank`, plus RRF with the dense leg when enabled |
| Field weights | No | A/B/C/D |
| Query | Quoted terms joined with OR | AND match, then OR broadening |
| Typed links | No | Yes |

## Background sync engine

In hybrid mode `SyncEngine` (`src/claude_memory/sync.py`) runs in a daemon thread. It shares one `LocalStore` connection and lock with the MCP server, so the two never race for the SQLite write lock.

- **Write path**: `memory_store` writes to local SQLite, then tries to push to the API at once. On failure the write goes into the `pending_ops` table.
- **Push**: sends queued ops; on success it records the server id and drops the op. An op is retried up to 5 times. An HTTP 422 (for example content over 1,400 characters) drops it at once.
- **Pull**: `GET /api/memories/sync?since=<last_sync_ts>`. The server wins on conflict; soft-deleted server rows are deleted locally.
- **Full resync**: at startup and about every 10 minutes, the local cache is replaced from the server.
- **Auth failure**: on 401 or 403 the engine logs a warning and stays local-only until a health check sees auth work again.
- **Orphans**: local rows that never synced are matched against server content before push, so they do not duplicate.
- Push failures never block pull.

The interval is `MEMORY_SYNC_INTERVAL` (default 60 seconds).

## Sharing and multi-user setup

Give each user a key with `API_KEYS`:

```bash
export API_KEYS='{"alice": "key-alice", "bob": "key-bob"}'
```

A key can also carry a scope: `{"muse": {"key": "...", "scope": "external"}}`. An `external` key may call only the operations listed in `EXTERNAL_ALLOWED_OPERATIONS` (`src/claude_memory/api/scopes.py`); every other route returns 403.

Each user's memories are private by default. A user can share one memory, or every memory with a tag (a live rule that also covers future memories), with `read` or `write` permission. Only the owner can delete. Groups for read visibility come from `MEMORY_GROUPS`, a JSON map of group name to member ids ([ADR-0008](adr/0008-read-visibility-owner-shares-groups.md)). Sharing needs the API; it is not available in SQLite-only mode.

To add a user: generate a key (`openssl rand -base64 32`), add it to `API_KEYS`, restart the API server, give the key to the user.

## Sensitive memories and secrets

The API server scans new content with `src/claude_memory/credential_detector.py`:

| Confidence | Patterns |
|---|---|
| 0.95 | Private keys, AWS access keys (`AKIA`/`ASIA`), GitHub tokens |
| 0.85 to 0.90 | Connection strings, Basic auth, Bearer tokens |
| 0.75 to 0.80 | `api_key=`, `password=`, `token=` assignments |
| 0.60 to 0.65 | Generic `secret=`/`credential=`, hex keys |

Detected secrets are redacted in the main column (for example `[REDACTED:private_key]`). A caller can also pass `force_sensitive: true`. The original is stored in the first available tier:

1. **HashiCorp Vault** KV v2, when `VAULT_ADDR` and `VAULT_TOKEN` are set (or Kubernetes service-account auth with `VAULT_ROLE`). Path: `<VAULT_PREFIX>/<user_id>/mem-<id>` under `VAULT_MOUNT`.
2. **AES-256-GCM**, when `MEMORY_ENCRYPTION_KEY` is set (32 bytes hex, or a passphrase hashed with SHA-256), in the `encrypted_content` column.
3. Plaintext, still redacted in the main column.

`secret_get` returns the original.

## Plugin hooks

| Hook | Event | What it does |
|------|-------|-------------|
| `pre-compact-backup.sh` | PreCompact | Saves the top 20 memories to a marker file |
| `post-compact-recovery.sh` | UserPromptSubmit | Re-injects them after compaction once, then deletes the marker |
| `user-prompt-recall.py` | UserPromptSubmit | Tells Claude to call `memory_recall` before it answers; skips short prompts and code |
| `auto-learn.py` | Stop (async) | Asks a judge model to extract durable facts from the last exchange (the last 5 every 5th turn) and stores them |
| `auto-allow-memory-tools.py` | PermissionRequest | Approves the memory tools without a prompt |

The auto-learn judge is tried in order: `claude -p --model haiku`, then local Ollama (`qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`, `phi3:mini`), then keyword heuristics. Events are deduplicated by SHA-256 of their content.

Debug switches: `DEBUG_CLAUDE_MEMORY_HOOKS=1` logs hook activity; `DISABLE_CLAUDE_MEMORY_AUTO_APPROVE=1` brings the permission prompts back.

## MCP tools

The stdio server (`src/claude_memory/mcp_server.py`) lists these tools. The first six are always present; the sharing and update tools appear when an API key is set.

| Tool | What it does |
|------|-------------|
| `memory_store` | Store a memory with category, tags, importance and expanded keywords |
| `memory_recall` | Search by context and expanded query |
| `memory_list` | List recent memories, optionally by category |
| `memory_delete` | Delete a memory by id |
| `secret_get` | Return the original content of a sensitive memory |
| `memory_count` | Counts by category, plus sync status |
| `memory_update` | Change content, tags or importance |
| `memory_share`, `memory_unshare` | Share or revoke one memory |
| `memory_share_tag`, `memory_unshare_tag` | Share or revoke every memory with a tag |
| `memory_shared_with_me`, `memory_my_shares` | List incoming shares and your sharing rules |

The API server also serves the same tool set over MCP streamable HTTP at `/mcp/mcp`, with the same bearer-token auth.

## API endpoints

All endpoints except `/health`, `/metrics` and the web UI need `Authorization: Bearer <api-key>`.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/health` | GET | Health check |
| `/metrics` | GET | Prometheus metrics |
| `/api/auth-check` | GET | Check an API key |
| `/api/users` | GET | List user ids |
| `/api/memories` | POST | Store a memory (over 1,400 characters returns 422) |
| `/api/memories` | GET | List memories (`?category=facts&limit=20`) |
| `/api/memories/recall` | POST | Search by context and expanded query |
| `/api/memories/{id}` | GET | One memory with its links |
| `/api/memories/{id}` | PUT | Update (owner or write share) |
| `/api/memories/{id}` | DELETE | Soft-delete (owner only) |
| `/api/memories/{id}/links` | POST | Add a typed link |
| `/api/memories/{id}/links/{dst_id}/{link_type}` | DELETE | Remove a typed link |
| `/api/memories/{id}/share` | POST | Share a memory |
| `/api/memories/{id}/share/{user_id}` | DELETE | Revoke a share |
| `/api/memories/share-tag` | POST, DELETE | Share or revoke a tag |
| `/api/memories/shared-with-me` | GET | Memories shared with you |
| `/api/memories/my-shares` | GET | Your sharing rules |
| `/api/memories/sync` | GET | Incremental sync (`?since=ISO-timestamp`) |
| `/api/memories/{id}/secret` | POST | Original content of a sensitive memory |
| `/api/memories/migrate-secrets` | POST | Re-encrypt secrets with the current Vault config |
| `/api/memories/import` | POST | Bulk import (JSON array) |
| `/api/categories`, `/api/tags`, `/api/stats` | GET | Counts for the UI |
| `/mcp/mcp` | GET, POST, DELETE | MCP streamable HTTP |

## Environment variables

### MCP server (client)

| Variable | Description | Default |
|----------|-------------|---------|
| `MEMORY_API_URL` | API server URL | `http://localhost:8080` |
| `MEMORY_API_KEY` | API key; setting it turns on hybrid mode | unset |
| `MEMORY_HOME` | Local storage directory | `~/.claude/claude-memory` |
| `MEMORY_DB` | SQLite path override | `$MEMORY_HOME/memory/memory.db` |
| `MEMORY_SYNC_INTERVAL` | Sync interval in seconds | `60` |
| `MEMORY_SYNC_DISABLE` | `1` for HTTP-only mode | unset |
| `MEMORY_RECALL_TIMEOUT` | Remote recall timeout in seconds (HTTP-only mode) | `30` |

`CLAUDE_MEMORY_API_URL` and `CLAUDE_MEMORY_API_KEY` are accepted as aliases.

### API server

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | required |
| `API_KEY` | Single-user key (user id `default`) | unset |
| `API_KEYS` | Multi-user JSON map, optionally with scopes | unset |
| `MEMORY_GROUPS` | JSON map of group to member ids | unset |
| `MEMORY_EMBEDDINGS_ENABLED` | `1` turns on embed-on-write and the dense recall leg | off |
| `MEMORY_EMBEDDING_BACKEND` | `onnx`, `voyage` or `bge` | `voyage` if `VOYAGE_API_KEY` is set, else `bge` |
| `VOYAGE_API_KEY` | Key for the hosted Voyage backend | unset |
| `VAULT_ADDR`, `VAULT_TOKEN` | Vault for sensitive memories | unset |
| `VAULT_ROLE` | Kubernetes auth role | `claude-memory` |
| `VAULT_MOUNT`, `VAULT_PREFIX` | KV mount and path prefix | `secret`, `claude-memory` |
| `MEMORY_ENCRYPTION_KEY` | AES-256 key when Vault is not used | unset |

## Running the API server

Only needed for sync across machines or sharing.

**Docker Compose** (API plus PostgreSQL 16, API on port 8000, dev key `dev-api-key`):

```bash
cd docker
docker compose up -d
```

The image build exports an embedding model to ONNX in its first stage, so the first build downloads several GB. The compose Postgres has no pgvector; migrations then skip the embedding column and recall stays lexical.

**From a clone:**

```bash
pip install -e ".[api]"
export DATABASE_URL="postgresql://user:pass@localhost:5432/claude_memory"
export API_KEY="your-secret-key"
uvicorn claude_memory.api.app:app --host 0.0.0.0 --port 8000
```

**Kubernetes:** a Helm chart is in `deploy/helm/claude-memory` and plain manifests are in `deploy/kubernetes/`.

```bash
helm install claude-memory deploy/helm/claude-memory \
  --set env.DATABASE_URL="postgresql://user:pass@host:5432/db" \
  --set env.API_KEY="your-key" \
  --set ingress.host="claude-memory.example.com"
```

## Database migrations

### PostgreSQL

The API server runs `alembic upgrade head` when it starts. To run it by hand: `DATABASE_URL=... alembic upgrade head`.

| Migration | Change |
|-----------|--------|
| 001 | `memories` table, generated `tsvector`, GIN index |
| 002 | `user_id`, `is_sensitive`, `vault_path`, `encrypted_content` |
| 003 | `deleted_at` soft delete, `updated_at` index for sync |
| 004 | `memory_shares` and `tag_shares` |
| 005 | pgvector `halfvec(1024)` embedding column and HNSW index (only when pgvector is available), concept-graph tables |
| 006 | `memory_links` typed links |
| 007 | GIN index `fastupdate=off` |

### SQLite

Versioned with `PRAGMA user_version` and migrated on startup. Current version: 2 (1 added `server_id`, 2 added `pending_ops.retry_count`).

## Development

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ViktorBarzin/claude-memory-mcp.git
cd claude-memory-mcp
uv sync --extra api --extra dev --extra vault
uv run pytest -q
uv run ruff check src/ tests/
uv run mypy src/claude_memory/
```

The API tests mock the database pool, so no PostgreSQL is needed. CI runs `uv sync --all-extras`, which also pulls the embedding backends.

Layout:

```
src/claude_memory/
  mcp_server.py     stdio MCP server (stdlib only)
  local_store.py    single serialized SQLite writer
  sync.py           background sync engine
  credential_detector.py, crypto.py, vault_client.py
  embeddings.py     embedding backends (onnx, voyage, bge)
  api/              FastAPI server: app, recall, auth, scopes, visibility, models
  ui/static/        web UI
hooks/              Claude Code hooks
commands/, skills/  /remember, /recall, memory-management skill
openclaw-plugin/    OpenClaw integration
migrations/         Alembic migrations
docker/, deploy/    Compose, Dockerfile, Helm chart, manifests
benchmarks/         offline retrieval harness
docs/adr/           architecture decisions
```

Design constraints of the client:

- `mcp_server.py`, `local_store.py` and `sync.py` use only the Python standard library, so the client runs in any Claude Code environment without `pip install`.
- Claude Code speaks NDJSON (one JSON object per line) over stdio.
- Startup must finish in about 15 seconds, so all network calls run in background threads.
- Output on stderr during startup makes Claude Code reject the server.
