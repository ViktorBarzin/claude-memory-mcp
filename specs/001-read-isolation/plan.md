# Implementation Plan: Per-user read isolation with groups

**Branch**: `wizard/read-isolation` | **Date**: 2026-12-16 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/specs/001-read-isolation/spec.md`

## Summary

One SQL clause, `visibility.visible_clause`, limits every read query to rows the caller may read. Group membership comes from `MEMORY_GROUPS`. Admin members get no clause, so their queries do not change. Share targets accept `group:<name>`.

## Technical Context

**Language/Version**: Python 3.12
**Primary Dependencies**: FastAPI, asyncpg, FastMCP
**Storage**: PostgreSQL 18 with pgvector 0.8.7 (HNSW on `halfvec(1024)`)
**Testing**: pytest; real Postgres through the migration-test fixture (Docker or `MEMORY_TEST_DATABASE_URL`)
**Target Platform**: Kubernetes, one pod on k8s-node1
**Project Type**: web service
**Performance Goals**: admin recall unchanged; restricted recall under the 2,500 ms alert
**Constraints**: no schema change; group changes through Terraform
**Scale/Scope**: 19,276 memories, 5 keys, 2 groups

## Constitution Check

No project principles are recorded in `.specify/memory/constitution.md`. CLAUDE.md rules apply: test first, `ruff check src/ tests/`, `mypy src/claude_memory/`, no `ruff format`.

## Project Structure

### Documentation (this feature)

```text
specs/001-read-isolation/
├── spec.md
└── plan.md
```

### Source Code (repository root)

```text
src/claude_memory/api/
├── visibility.py      # new: groups, Viewer, visible_clause      (read.*, groups.config)
├── recall.py          # lexical AND/OR, dense, link row fetch    (read.every-surface, read.dense-not-starved)
├── app.py             # list, get, tags, categories, users, shares, MCP tools
├── permissions.py     # read and write checks match group targets (share.group-write)
└── auth.py            # refuses group:-prefixed user ids          (groups.reserved-prefix)
src/claude_memory/ui/static/js/memories.js   # typeahead offers group:<name> (share.typeahead-groups)
tests/test_read_isolation.py                 # one test per requirement ID
docs/adr/0008-read-visibility-owner-shares-groups.md
```

**Structure Decision**: single service; the change stays inside `api/` plus one UI line.

## Rollout

1. infra: `MEMORY_GROUPS={"admin":["wizard","muse","codex"]}` on the claude-memory stack, before the image.
2. infra: the devvm provisioner mints a missing memory key into Vault `secret/claude-memory#api_keys`.
3. this repo: merge; Woodpecker deploys the image.
4. Verify live as wizard (admin), emo, and ancamilea (no rows, no shares).

## Complexity Tracking

None.
