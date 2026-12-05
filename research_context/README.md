# Research context index (workflow V2; schema v1)

This branch is a **control-plane index**, not the source tree for scientific development.
It is intentionally separate from the historical main branch and experimental branches.
The current state is in [STATE.json](STATE.json); instructions are in [../AGENTS.md](../AGENTS.md).
Use the branch name for discovery and an immutable commit SHA for citation/audit.

## Design

- GitHub is authoritative for scientific code, approved evidence, configuration, seeds,
  failures and versioned decisions. The index points to exact source commits, not copies.
- A private handoff page is a short pointer to this branch and the last verified index
  revision/commit, not another detailed scientific ledger.
- A completed study, a successful CI job, an independently checked result, a candidate
  claim and an approved next experiment are different statuses.
- Preserve old snapshots in Git history; do not add diary entries to the current index.
  Store the full experiment and new evidence in its own study directory and update
  the paper-note ledger only for genuinely reviewed evidence.

## Schema v1

| Field | Meaning |
|---|---|
| schema_version, revision, as_of | Format version, monotonically increasing checkpoint, review date |
| refs | Full immutable Git commit, branch name at review, and purpose |
| science | Latest independently reviewed science and limitations; not the latest engineering commit |
| decisions | Stable decision IDs, status, source reference, and replacement links if applicable |
| evidence | Compact IDs with report path and ref key; full detail in paper notes |
| tasks | Ordered actionable work, explicit status, blockers, and approval boundary |
| engineering | Current CI/PR scope, activation status, data-integrity issues |
| next_action | One narrowly scoped action to resume; not automatic authorization for experiments |

Resolve a source object `{ref, path}` as:
`https://github.com/Xuyysy/muon-imaging-reconstruction/blob/<refs[ref].sha>/<path>`.
Paths and SHA references are to repository files; use a GitHub connector if access requires it.
Before advancing an evidence or task state, verify the source and distinguish a proposal
from an executed result. A moving branch must be rechecked at session startup.

## Sync protocol (single writer per checkpoint)

1. Read live STATE.json and capture the context branch head. Check actual science
   branch heads and PR/Actions status; a newer unreviewed branch is not accepted evidence.
2. Review relevant reports and source diffs. Preserve old data and negative results.
   Synchronize the GitHub paper-note ledger if scientific evidence actually changed.
3. Update STATE.json with the current file blob SHA (or use an equivalent
   conflict-detecting Git commit). Increment revision exactly once for each checkpoint.
   Add new decision IDs rather than silently replacing contrary decisions. Do not move
   the science pointer just because documentation or CI was updated.
4. Fetch the committed JSON by immutable commit, parse it, resolve all changed
   references and check that the claimed science/notes/automation tips agree with
   GitHub. Check actual Actions and PR state separately.
5. Update the private Notion entry's small pointer block with the revision and
   verified index commit. Keep old pages as history and update the evidence ledger
   only when it changes. If either side fails, report the incomplete transaction
   and repair it on the next session before taking new scientific action.

No background or cross-service automatic write is configured. There are no Notion
API secrets, new dependencies, new simulations, or new training in this scheme.
No automatic merge, overwrite of results, or change to the repository default branch.
The index must not contain private chat details, private workspace identifiers or credentials.

## External design references

- [The Turing Way: reproducible project template](https://github.com/the-turing-way/reproducible-project-template)
- [AGENTS.md](https://github.com/agentsmd/agents.md)
- [Markdown decision records](https://github.com/adr/madr)
- [Workflow Run RO-Crate](https://github.com/ResearchObject/workflow-run-crate)
- [DataLad](https://github.com/datalad/datalad)

These are design references, not installed dependencies or evidence of scientific novelty.

## V2 integration and automated checks

`research/integration` is a candidate engineering baseline with reviewed scientific code, exact paper-note copies and bounded CI; its status is in STATE.json. The context branch is never a scientific development baseline. `validate.py` checks JSON consistency and Git object/path existence on context pushes. Branch drift is reported for review, not interpreted as scientific failure. CI is not an automatic merge or a scientific acceptance gate. Read actual run status separately. See `EXTERNAL_TRIAGE.md` for preliminary external-source review; this is not a finalized research direction.
