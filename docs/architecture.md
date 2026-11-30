# Architecture

Three pillars. The design goal is singular: **no single machine is required for the write
or refresh path.**

## 1. Write = git commit

A memory or decision is a markdown/JSON file committed under `data/`. This works from any
device with git, **offline** — commits queue locally and push on reconnect. Git commit
ordering serializes writers, so **split-brain is structurally impossible**: there is no
"promote a new primary" step to get wrong. One writer per dataset, enforced by git itself.

`data/` layout:
- `data/memory/*.md` — memories. `feedback*`, `reference*`, else `memory` — weighted at recall.
- `data/decisions/*.md` — decisions; highest trust (they read as authoritative to an agent).
- `data/manifests/*.json` — structured stores (contacts, topics, capabilities, …).

## 2. Build = a pipeline (`.github/workflows/index.yml`)

On push to `data/**` (and nightly), a GitHub Actions job runs `tools/index.py`:
checkout → embed each chunk (`gemini-embedding-001`, dim 3072) → write `memory.db`
(SQLite FTS5 keyword index + `embedding BLOB`) → **integrity floor** (non-empty,
fully embedded, min size) → **keyless Sigstore/Cosign signing** (`cosign sign-blob`) →
publish `memory.db` + `manifest.json` + `cosign.bundle` as a **Release asset**.
`concurrency: index` serializes runs.

The indexer takes **no machine-specific paths** — it is driven by `ANAMNESIS_DATA_DIR`,
`ANAMNESIS_DB`, and `GEMINI_API_KEY` — so the *same script* runs on a runner or a laptop.
`tools/anamnesis-rebuild.sh` is that local twin: any machine can hand-produce a release when
the CI itself is the broken thing.

## 3. Serve = disposable replicas

Each serving machine runs `tools/pull-and-serve.sh` on a timer: fetch the latest Release →
**verify provenance** (Sigstore/Cosign certificate identity pinned to the repo's main workflow) →
**verify checksum** (SHA-256 against manifest) → **integrity floor** (min size, chunk count) →
**atomic `mv`** into place. N replicas, none individually required. A reader can use any
live one.

### Serving

`tools/recall.py` is the retrieval core (FTS5 candidates → embedding cosine rerank, keyword
fallback when embeddings are unavailable). `tools/mcp_server.py` exposes it, plus writes,
synthesis, provenance tracing and ontology queries, as [Model Context Protocol](https://modelcontextprotocol.io)
tools over stdio or HTTP. Two topologies work with the same code:

- **Pipeline + replicas** — CI builds and signs `memory.db`; each replica runs the server
  with `ANAMNESIS_ROLE=replica` (reads only). Writes are git commits.
- **Single primary** — one machine indexes and serves; `store_*` tools write memory files
  (optionally auto-committed) that the next index run embeds. Git remains the source of
  truth, so the primary is replaceable by a rebuild.

### Ontology

`tools/anamnesis_ontology.py` compiles git-tracked registries (agent rules in
`CLAUDE.md`/`AGENTS.md`, the decision log, capabilities, entities/contacts — configured in
`data/dictionary.json`) into rebuildable `ontology_nodes`, `ontology_claims` and
`ontology_evidence` tables, each row carrying its provenance. Links between chunks use
stable logical coordinates (`source path + heading slug`) rather than row ids, so a full
re-index rebinds them as long as the file path and heading are unchanged. Renaming either
changes the key: `ontology_audit` then counts the link as unresolved, and
`SELECT id, from_chunk_id, target_source_path, target_heading_slug FROM nugget_links
WHERE resolution_status = 'unresolved'` lists the rows to repair. `ontology_impact` answers "what depends on / breaks if X";
`ontology_audit` reports unresolved links, contradictions and unverified claims.

`tools/ontology_gate.py` (and the read-only `ontology_check` MCP tool) builds a
pre-execution gate over the same `ontology_nodes` table: shell hooks and pre-flight
checks verify target entity status (`active` vs `retired` / `deprecated`) in
sub-millisecond local SQLite reads, returning structured repair hints pointing to any
`replaced_by` target and failing open cleanly if the replica DB is not built yet.

## Latency & consistency

Reads are local and fast. Write→recallable is roughly *commit + CI + replica-pull* (minutes),
i.e. eventually consistent across sessions. The only thing given up is instant
read-your-own-write on a primary — rarely needed, since a session already holds what it just
wrote. Memory is a *cross-session* substrate.

## Security model

Making any machine a writer to a shared, agent-trusted memory enlarges the poisoning surface.
Controls, in rough priority:

| Control | Why |
|---|---|
| **Protect the pipeline** — CODEOWNERS/branch-protection on `.github/**` + `tools/**`; data commits touch only `data/**` | The workflow holds the embedding key; a data-write credential must not be able to edit it. |
| **Verify artifacts before serving** — keyless Sigstore/Cosign signature + SHA-256 checksum + sanity floor before atomic swap | A poisoned release would otherwise become trusted context on every replica. Keyless OIDC binds signatures to the repository workflow on `main` without long-lived keys on runners. |
| **Quarantine high-trust writes** — decisions land on a review branch, merge after a window | A single injected "decision" must not silently become authoritative for every future session. |
| **Attributable writes** — carry the writer's identity in each commit | So a bad entry is traceable to who/what wrote it. |
| **Per-client server tokens** — hashed, scoped (read/write), revocable individually; header-only by default; OAuth with an allowlist for GUI connectors | A leaked token is one revocation, never a full rotation, and never sits in a URL. |
| **Split credentials** — replicas pull with a read-only, releases-scoped token; writers use a separate write token | A compromised read-only replica must not gain write access. |

None of these are exotic; they're the difference between a memory an agent can trust and one
an attacker can rewrite.
