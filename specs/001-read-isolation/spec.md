# Feature Specification: Per-user read isolation with groups

**Feature Branch**: `wizard/read-isolation`

**Created**: 2026-12-16

**Status**: Draft

**Input**: User description: "Give the memory store a per-user read filter, so a user sees only their own memories and the ones shared with them. Use groups: an admin group reads everything (wizard, muse, codex for now), and a share can name a group so a new member sees it without a re-share."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - A new user sees only their own memories (Priority: P1)

Ivan joins the devvm and uses `homelab memory`. His recall, list and get return his own memories and the ones shared with him. He never sees Viktor's or Emil's memories unless one of them shares.

**Why this priority**: This is the reason for the change. Today every key reads every memory.

**Independent Test**: Seed memories for three owners, call every read surface with a key that owns nothing and has no shares, and get zero rows back.

**Acceptance Scenarios**:

1. **Given** memories owned by wizard and emo and none shared with ivan, **When** ivan recalls, lists, or reads tags and categories, **Then** no wizard or emo memory, tag or category appears.
2. **Given** a wizard memory id, **When** ivan gets it by id, **Then** the answer is 404, the same as for an id that does not exist.
3. **Given** ivan owns a memory, **When** he recalls a matching query, **Then** his memory comes back.

---

### User Story 2 - Sharing still works, now also to groups (Priority: P1)

An owner shares one memory or one tag with a user or with `group:<name>`. Every member of that group reads it, including members added later.

**Why this priority**: With the filter on, sharing is the only way for content to cross owners. emo depends on the ~150 tags wizard already shares.

**Independent Test**: Share a memory with a user, a tag with a group, and check who reads which rows.

**Acceptance Scenarios**:

1. **Given** wizard shares tag `k8s` with emo, **When** emo lists, **Then** emo sees wizard's `k8s` memories and no other wizard memory.
2. **Given** wizard shares a memory with `group:shop` and ivan is in `shop`, **When** ivan gets it by id, **Then** he reads it.
3. **Given** a write-share to `group:shop`, **When** ivan updates the memory, **Then** the update succeeds.
4. **Given** a share target `group:nope` that is not configured, **When** the owner shares, **Then** the answer is 400.

---

### User Story 3 - The admin group reads everything (Priority: P2)

wizard, muse and codex are in the `admin` group. They read every memory, as they do today.

**Why this priority**: Viktor's recall quality and his agents depend on reading the whole store.

**Independent Test**: As an admin member, recall and list return the same rows as before the change.

**Acceptance Scenarios**:

1. **Given** memories owned by emo and ivan, **When** muse lists, **Then** they appear.
2. **Given** an admin member, **When** they update a memory they do not own and that is not write-shared with them, **Then** the answer is 403 as today.

---

### Edge Cases

- `MEMORY_GROUPS` is not valid JSON or has a bad entry: that entry, or the whole value, is dropped and logged at startup. Nobody gains access from a broken config.
- An `API_KEYS` user id that starts with `group:` would collide with a share target: the entry is dropped and logged.
- A restricted user owns few memories: the dense leg still returns their nearest visible neighbours instead of an empty list.
- A supersede link points from a visible memory to a hidden one: recall does not attach or substitute the hidden row, and both visible rows superseded by one hidden head are still served.
- A write-share holder can change a memory's tags, and tags decide tag-share readers, so a write share also lets its holder widen who reads the memory.

## Requirements *(mandatory)*

### Functional Requirements

- **read.own-and-shared**: A non-admin caller MUST read only memories they own, memories shared with them, and memories shared with a group they belong to. A share is a memory share or a tag share.
- **read.every-surface**: The rule in `read.own-and-shared` MUST apply to recall (every leg and every link-attached row), list and its total, get by id, tags, categories, the MCP list, recall and count tools, and the read check for creating a link. Recall and get MUST follow and list only links whose two ends the caller can read.
- **read.get-hidden-404**: Get by id on a memory the caller cannot read MUST answer 404, with the same body as a missing id.
- **read.hidden-looks-missing**: Update, delete and link creation on a memory the caller cannot read MUST answer exactly as for an id that does not exist. A memory the caller can read but not write still answers 403.
- **read.admin-group**: A member of the group named `admin` MUST read every memory, with the same results as before this feature.
- **read.dense-not-starved**: For a non-admin caller, the dense leg MUST return nearest neighbours drawn from that caller's visible memories, not a filtered remnant of the global nearest neighbours.
- **groups.config**: Group membership MUST come from the `MEMORY_GROUPS` setting, a JSON object of group name to a list of user ids. A malformed value or entry MUST be dropped and logged at startup.
- **groups.reserved-prefix**: An `API_KEYS` user id that starts with `group:` MUST be rejected.
- **share.group-target**: An owner MUST be able to share a memory or a tag with `group:<name>`. An unconfigured group name MUST answer 400.
- **share.group-write**: A write-share to a group MUST grant write to every member.
- **share.typeahead-groups**: `GET /api/users` MUST also list the configured group names, and the UI share fields MUST offer them as `group:<name>`.
- **write.unchanged**: Update, delete and secret reveal MUST keep today's owner and share checks, with one change: when several shares reach the caller (to them, to a group, by memory or by tag), the strongest one decides. Membership of `admin` MUST NOT grant write.

### Key Entities

- **Group**: a name and its member user ids, from configuration. `admin` is the one group with a built-in meaning.
- **Share target**: a user id, or `group:<name>`. Stored in the existing share tables.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **outcome.no-foreign-rows**: A key with no shares and no group gets zero rows owned by anyone else on every read surface, in tests and on the live service.
- **outcome.admin-unchanged**: An admin member's list total and recall top-5 on replayed prompts match the results before the deploy.
- **outcome.restricted-recall-latency**: Recall for a restricted user stays under the existing 2,500 ms latency alert.

## Assumptions

- The share tables keep their schema. A group target is the text `group:<name>` in `shared_with`.
- New users get a key from the devvm provisioner, which mints one into Vault. That change lives in the infra repo.
- Group changes are rare. A change to `MEMORY_GROUPS` restarts the pod (~80 s).
- Sensitive memories keep their redaction. The filter decides which rows a caller sees, and redaction still applies to those rows.
