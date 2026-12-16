# Read visibility: owner, shares and groups

Until 2026-12-16 every key read every memory. Recall, list and get filtered only on
`deleted_at` (memory #13255), and the share tables gated writes only. A new devvm user,
Ivan, was about to get `homelab memory`, and he must not read Viktor's or Emil's memories.

## Decision

1. **A caller reads what they own, what is shared with them, and what is shared with a
   group they are in** (`read.own-and-shared`). The rule is one SQL clause,
   `visibility.visible_clause`, added to every read query (`read.every-surface`).
2. **Groups, not per-user grants.** `MEMORY_GROUPS` in the claude-memory Terraform stack
   maps a group name to user ids. A share target may be `group:<name>`, so a member added
   later reads earlier shares with no re-share (`share.group-target`). Viktor chose groups
   over per-user grants so that access follows a role, not one account.
3. **The group named `admin` reads everything** (`read.admin-group`). Members on
   2026-12-16: wizard, muse, codex. Viktor accepted that muse, a third-party assistant,
   then reads every user's memories; the alternative offered was a separate `assistant`
   group with tag shares. Admin queries carry no clause, so their SQL and results do not
   change.
4. **Writes keep their owner and share checks** (`write.unchanged`), except for point 7. Admin membership grants no write.
5. **Fail closed.** A malformed `MEMORY_GROUPS` yields no groups, and so no bypass
   (`groups.config`). A user id that starts with `group:` is refused (`groups.reserved-prefix`).
6. **A hidden memory looks missing.** Get answers 404 like a missing id
   (`read.get-hidden-404`), and update, delete and link creation answer as they do for a
   missing id (`read.hidden-looks-missing`), so the id space does not reveal which
   memories exist. Recall and get drop the caller's own links whose other end they can no
   longer read.
7. **The strongest share wins for write.** Before, a matching memory share decided alone,
   so a read memory share hid a write tag share. With group targets several shares can
   reach one caller, and the code now takes the strongest (`write.unchanged`).

## Consequences

- The dense leg for a non-admin runs with `hnsw.iterative_scan = strict_order`
  (`read.dense-not-starved`). HNSW filters after picking its 40 candidates, so without it a
  caller with few rows gets an empty leg. The scan stops at `hnsw.max_scan_tuples`
  (20,000). The store held 19,276 memories at the time, so a caller with almost nothing
  visible walks nearly the whole index. Once the store passes 20,000 rows, such a caller
  can miss a far-away row of their own.
- Measured on the live store, warm, before the deploy (third run of each query):

  | Query | admin | emo | no visible rows |
  |---|---|---|---|
  | OR-broaden, 40-term prompt | 338 ms | 732 ms | 538 ms |
  | dense, limit 50 | 4.8 ms | 12.5 ms | 845 ms |

  The restricted cost is the visibility clause evaluated on every row the OR-broaden
  matches. Recall stays under the 2,500 ms alert. A precomputed visible-id set would cut
  it if restricted users grow; that is a later change, not part of this one.
- Changing a group restarts the pod (~80 s), because the setting is an env var.
- A write-share holder can edit tags, and tags decide who reads through a tag share. So a
  write share also lets its holder widen a memory's readers. Writes could always change
  tags; this change makes tags part of who reads.
- `/metrics` still reports the global memory count without authentication. It is an
  aggregate and predates this change.
