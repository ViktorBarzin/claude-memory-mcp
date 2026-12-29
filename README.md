# Claude Memory MCP

Persistent memory for Claude Code that survives new sessions, context compaction and a change of machine. It is a Claude Code plugin: an MCP server with a local SQLite store, hooks that make Claude recall before it answers and learn after it answers, and an optional API server that syncs memories between machines and users.

```
You:    /remember I prefer Svelte for new frontend apps
        ... three weeks later, new session, other laptop ...
You:    build me a dashboard for this API
Claude: I'll set up a SvelteKit project, since that's your preference.
```

## How it works

```mermaid
flowchart LR
  subgraph cc["Claude Code session"]
    hooks["Hooks<br/>recall nudge, auto-learn,<br/>compaction backup"]
    claude["Claude"]
    mcp["MCP server (stdio)<br/>mcp_server.py"]
    sqlite[("Local SQLite<br/>FTS5 index")]
    sync["SyncEngine<br/>background thread"]
  end
  subgraph server["Optional API server"]
    api["FastAPI<br/>REST + MCP over HTTP"]
    pg[("PostgreSQL<br/>tsvector, optional pgvector")]
    vault[("Vault or AES-GCM<br/>sensitive content")]
  end
  hooks --> claude
  claude -- "memory_store / memory_recall" --> mcp
  mcp --> sqlite
  sync <--> sqlite
  sync -- "push queued writes,<br/>pull changes every 60 s" --> api
  api --> pg
  api --> vault
```

*Claude reads and writes the local SQLite store; the sync engine copies changes to and from the API server when one is configured.*

```mermaid
sequenceDiagram
  participant U as You
  participant H as Hooks
  participant C as Claude
  participant M as MCP server
  U->>H: prompt
  H->>C: "call memory_recall before you answer"
  C->>M: memory_recall(context, expanded_query)
  M-->>C: ranked memories
  C-->>U: answer that uses them
  H->>H: Stop hook: judge model reads the exchange
  H->>M: store new corrections, preferences, decisions
```

*One turn: recall before the answer, learning after it.*

- **MCP server** (`src/claude_memory/mcp_server.py`): a stdio server that uses only the Python standard library. It exposes `memory_store`, `memory_recall`, `memory_list`, `memory_delete`, `secret_get` and `memory_count`, plus sharing and update tools when an API key is set.
- **Local store** (`local_store.py`): SQLite with an FTS5 index, ranked by BM25 blended with each memory's importance. When Claude stores a memory it also writes at least 5 related keywords, which are indexed with it, so a later question can match words the memory does not contain.
- **Hooks** (`hooks/`): `user-prompt-recall.py` tells Claude to recall first; `auto-learn.py` runs after each answer and extracts durable facts with Haiku, or local Ollama, or keyword rules as fallbacks; `pre-compact-backup.sh` and `post-compact-recovery.sh` carry the top memories across a context compaction; `auto-allow-memory-tools.py` removes the permission prompts.
- **Sync engine** (`sync.py`): writes land locally first and push at once; a failed push waits in a `pending_ops` queue. It pulls server changes every 60 seconds and replaces the cache in full every 10 minutes.
- **API server** (`src/claude_memory/api/`): FastAPI on PostgreSQL. It adds per-user keys, sharing, typed links between memories, credential detection with encryption at rest, and an optional semantic search that fuses pgvector embeddings with the text search.

Each memory is capped at **1,400 characters**, so recall always returns it whole. Longer knowledge is split into several self-contained memories, joined by typed links (`supersedes`, `resolved-by`, `part-of`, `see-also`) on the API server.

| Mode | Set | Behaviour |
|------|-----|-----------|
| **SQLite-only** | nothing | Everything local, works offline |
| **Hybrid** | `MEMORY_API_URL`, `MEMORY_API_KEY` | Local reads, background sync to the API |
| **HTTP-only** | the above and `MEMORY_SYNC_DISABLE=1` | Every call goes to the API, no local cache |

## Getting started

You need Claude Code, `python3` 3.11 or later, `jq` and the `sqlite3` command line tool. The compaction hooks use `jq` and `sqlite3`; the client installs no Python packages.

**1. Clone and start Claude Code with the plugin:**

```bash
git clone https://github.com/ViktorBarzin/claude-memory-mcp.git ~/claude-memory-mcp
claude --plugin-dir ~/claude-memory-mcp
```

`--plugin-dir` loads the plugin for that session, with its MCP server, hooks and the `/remember` and `/recall` commands. Add it to a shell alias to load it every time. Memories go to `~/.claude/claude-memory/memory/memory.db`.

**2. Try it:**

```
/remember I prefer dark mode in all applications
/recall UI preferences
```

**3. Optional, sync across machines:** run the API server and point each client at it. Docker Compose starts it with PostgreSQL on port 8000 and the dev key `dev-api-key`.

```bash
cd ~/claude-memory-mcp/docker && docker compose up -d
export MEMORY_API_URL="http://localhost:8000"
export MEMORY_API_KEY="dev-api-key"
claude --plugin-dir ~/claude-memory-mcp
```

The first image build downloads several GB, because it exports an embedding model. For production, Helm and plain Kubernetes manifests are in `deploy/`; see [Running the API server](docs/reference.md#running-the-api-server).

**MCP server only, without hooks or commands:**

```bash
claude mcp add claude_memory -e PYTHONPATH=$HOME/claude-memory-mcp/src \
  -- python3 $HOME/claude-memory-mcp/src/claude_memory/mcp_server.py
```

**Develop:**

```bash
uv sync --extra api --extra dev --extra vault
uv run pytest -q
```

## Reference

[docs/reference.md](docs/reference.md) has the details:

- [Search](docs/reference.md#search): FTS5 and PostgreSQL ranking, the dense leg
- [Sync engine](docs/reference.md#background-sync-engine): retries, conflicts, auth failures
- [Sharing and multi-user setup](docs/reference.md#sharing-and-multi-user-setup)
- [Sensitive memories](docs/reference.md#sensitive-memories-and-secrets): detection, Vault, AES-GCM
- [Hooks](docs/reference.md#plugin-hooks), [MCP tools](docs/reference.md#mcp-tools), [API endpoints](docs/reference.md#api-endpoints), [environment variables](docs/reference.md#environment-variables), [migrations](docs/reference.md#database-migrations)

Design decisions are in [docs/adr/](docs/adr/).

## License

Apache License 2.0. See [LICENSE](LICENSE).
