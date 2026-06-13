---
name: milestone
description: >
  Milestone checkpoint for crafter-rtfm: verify -> knowledge curation -> commit
  everything. Use when a meaningful unit of work is done ("milestone", "checkpoint
  this", validation gate cleared, build phase finished, ADR accepted) so every commit
  carries a curated, consistent knowledge base.
---

# Milestone checkpoint

Authoritative procedure: `knowledge/_schema/PROCESS.md` § "Milestone checkpoint".
Curate first, commit second — so every commit contains a KB consistent with its code.

1. **Verify** — all must pass, else report and STOP (no broken or non-public-ready
   checkpoint):
   - `uv run pytest -q`
   - `uv run ruff check .` and `uv run ruff format --check .`
   - `bash scripts/publish_check.sh` — no personal/internal references in tracked files
   - For non-trivial code changes, spawn the **code-reviewer** agent on the diff since
     the last milestone; fix blockers before committing, record important-but-deferred
     findings in the LOG entry.
2. **Curate**:
   - route every learning signal since the last checkpoint (PROCESS.md table); fill the
     Result/Lesson sections on any experiment page this work concluded (never retro-edit
     a prior Result — supersede with a new experiment);
   - touched-page lint: `INDEX.md` lists everything, frontmatter honest
     (`last_reviewed` bumped on changed pages), `[[links]]` resolve or are queued under
     "Wanted pages", `SOURCES.md`/`QUEUE.md` consistent;
   - `LOG.md` entry: `## [date] curation | milestone: <name>` — what changed, what was
     learned, what's next.
3. **Commit** — `git add -A`, then review `git status` for files that don't belong
   (delete or defer them deliberately — nothing stays uncommitted), single commit:

   ```
   milestone: <name>

   Code: <summary>
   Knowledge: <pages added/updated, decisions, lessons>
   ```

Name the milestone like a result, not an activity ("no-text RL fails the R1 gate, oracle
solves" — not "worked on the harness").
