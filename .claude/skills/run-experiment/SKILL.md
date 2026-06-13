---
name: run-experiment
description: >
  Run a crafter-rtfm validation/measurement experiment end-to-end: hypothesis -> setup
  -> run -> durable experiment page -> route learnings. Use for harness runs, baseline
  comparisons, and ablations. For the mandatory-reading gate specifically use
  /validate-gate (which builds on this).
---

# Run an experiment

An experiment is only real once it is a page in `knowledge/experiments/`.

1. **Before running** — create `knowledge/experiments/NNNN-<slug>.md` from
   `knowledge/_schema/templates/experiment.md` with the hypothesis written *first*
   (falsifiable, one sentence) and the planned setup + the pass/fail thresholds.
   Pre-registration is the point: decide what counts before seeing the numbers.
2. **Run** — explicit seeds; eval seeds disjoint from any training seeds. Record the
   command line, the seeds, and `git rev-parse --short HEAD` in the page. Heavy artifacts
   go to `runs/` (gitignored); the page links them.
3. **Record** — numbers into the Result section exactly as observed: facts first, no
   interpretation, never retro-edited (a follow-up experiment supersedes).
4. **Route learnings** (PROCESS.md table) — update affected pages; propose an ADR if an
   architectural choice fell out; a recurring concept -> new page candidate.
5. **Bookkeep** — `INDEX.md` line, `LOG.md` entry. Conclude at a `/milestone` if the
   result is checkpoint-worthy.
