# Research continuation instructions

This is a lightweight **context branch**, not a scientific development baseline.
Read `research_context/STATE.json` first (one compact machine-readable snapshot).
Use the exact scientific commit specified in that snapshot for new scientific work.
Do not check out this branch as a substitute for that commit.

## Startup (fresh session)
1. Read STATE.json from the live `research/context` branch and capture its commit SHA.
2. Check the repository's actual branch tips, open PRs, and any newer scientific
   delivery. A newer timestamp or a green CI run is not independent scientific acceptance.
3. Read the relevant SHA-pinned evidence reports only; load historical logs only
   when resolving a conflict or auditing a claim. Never rely on old chat text alone.
4. If the authorized private handoff entry links a separate compute-state index,
   read its live revision and fixed checkpoint. Inspect newer result manifests for
   the active compute task, then verify the relevant pinned evidence and budget.
   If access is unavailable, report compute state as unknown; never rerun to fill
   the gap. A worker completion notice is not review acceptance.
5. State the latest accepted scientific and, when relevant, compute checkpoints,
   blockers and next action. Do not repeat completed tasks, reset reservations,
   or treat proposals as approvals.

## Execution
- Prefer direct repository work for scoped edits, branch/PR management, tests,
  evidence maintenance and review. If Codex offers materially better quality,
  give the researcher a complete copy-ready task with recommended model/effort,
  exact base SHA, scope, budget, deliverables, stop criteria and forbidden changes.
  No separate permission question is needed to *provide the instruction*;
  do not silently launch it.
- Researcher approval is still required for new costly simulations, neural
  training, budget increases, frozen statistical protocol changes, direction
  changes and mainline merges. Work in isolated branches; preserve negative
  results, original seeds and raw data. Never confuse proposals, executed work,
  CI success, independent audit and accepted claims.
- Distinguish simulation truth (evaluation only) from inference inputs, and
  numerical checks from physical validation and scientific novelty.
- Repository is publicly visible at the time of setup. Do not copy private
  conversation content, private workspace links, credentials or unpublished
  material not already authorized for the repository.

## Checkpoint transaction
1. Verify delivery against its exact commit, scope, evidence and failure logs.
2. Update relevant paper notes at a separately identified ref for new audited
   scientific evidence. Keep previous source runs immutable.
3. Edit STATE.json in a single Git commit, increment revision and update only
   changed fields. Record decision status, evidence SHA/path, limitations,
   latest accepted checkpoint, pending work and next action. For a changed
   decision record a new ID and supersedes pointer, preserving its rationale.
4. Fetch the new state by its exact commit and verify it. Reconcile private
   handoff entry to the verified state commit/revision; do not duplicate the
   full state in Notion. On a partial failure mark sync incomplete and repair
   the pointer rather than writing new science. Never claim a sync occurred
   outside an actual session or configured service.
5. For remote-compute deliveries, reconcile the private compute index first,
   then update the public engineering summary when materially changed, and finally
   reconcile the private handoff pointers to both verified commits. Do not expose
   private repository links in this public branch. Never silently reset budget or
   repeat work to repair an incomplete sync. No background sync is assumed.
6. Git history is the audit trail; keep STATE.json compact. CI artifacts may
   expire and are not the durable scientific archive.

See `research_context/README.md` for schema and maintenance details.
