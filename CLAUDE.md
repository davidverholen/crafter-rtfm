# crafter-rtfm

A standalone, pip-installable **benchmark environment**: a read-the-manual-to-learn-the-
dynamics grounding benchmark built on the original Crafter. This is a benchmark-env **build
project** — the deliverable is the env + its grounding-verification harness, built to spec.

**Goal:** extend Crafter with additional achievements that are **hidden from pure exploration
but unlockable only by reading a per-episode tutorial** (triggers randomized each episode so the
agent must keep reading, not memorize) — so tutorial-gated points are a direct, unfakeable
measure of grounding. Full design: the requirements doc below.

**Source of truth: [`knowledge/design/requirements.md`](knowledge/design/requirements.md).**
Read it before any design or implementation work. `knowledge/INDEX.md` navigates the rest.

## The two hard gates (do not skip)

1. **Verify-gap-FIRST.** Before writing *any* env code, read the prior art queued in
   [`knowledge/sources/QUEUE.md`](knowledge/sources/QUEUE.md) (CrafText, RTFM,
   Messenger/EMMA, SILG, LDD) — a deep literature pass, not two searches. Confirm the gap is
   real: *rich-world + mandatory-read-to-learn-DYNAMICS + framework-agnostic*. If an existing
   env already fills it, reuse/port it and stop. Steal designs + baselines from the prior art.
2. **P1 validation gate** (the critical build milestone). After R1 randomized recipes +
   templated manual + the harness: **no-text RL must FAIL and the oracle must SOLVE**, and a
   manual-conditioned agent must beat no-text. If no-text still solves it, the env design
   failed — fix it before continuing. Wire this gate in as a test.

Keep the core distinction straight: instruction-following (text = goal) is *not* our target;
reading-to-learn-dynamics (text = the rules) is.

## Commands

```bash
uv run pytest -q                          # tests (keep the suite fast)
uv run ruff check . && uv run ruff format .   # lint/format
```

uv-managed (Python 3.12). The env core stays free of deep-learning deps (no torch/jax) —
keep the benchmark framework-agnostic (ADR 0001).

## Layout

- `src/crafter_rtfm/` — the package: `env.py` (gym `Dict{image,manual}` wrapper + harness
  modes + staging + `one_shot` + mechanism dispatch), `manual.py`, `rituals.py` (R0
  action-sequence), `world_rituals.py` (R0 world-conditioned), `recipes.py` (R1 randomized
  recipes), `harness.py` (grounding API + scripted baselines incl. adaptive `SearchPolicy`),
  `splits.py` (content-disjoint held-out splits). `baselines/` — the OPTIONAL torch-isolated
  learner (`crafter-rtfm[baselines]`); the core never imports it. Consumed handoffs:
  `../commons/handoffs/`. Roadmap: `knowledge/design/roadmap.md`. Arch: `…/env-architecture.md`
- `tests/` — pytest; gates are hard CI assertions: `test_p0_env.py`,
  `test_r0_rituals.py::test_p1_mandatory_reading_gate`,
  `test_r0_world.py::test_world_conditioned_staged_gate`,
  `test_r1_recipes.py::test_r1_recipe_staged_gate`,
  `test_r1_vision_safe.py` (HO-0006: `one_shot` closes the within-episode-search leak),
  `test_r1_reading_shaping.py` (HO-0007: dense reading-gated shaping for ignition),
  `test_rung4_api.py` (HO-0005 env-API surface),
  `test_baselines.py::test_learner_follows_swapped_manual` (torch-only, skipped in core CI),
  `test_core_quarantine.py` (no DL framework in core)
- `knowledge/` — the curated, agent-maintained knowledge base (see below)
- `.claude/` — this project's own skills + subagents (see below); `scripts/` — repo tooling

## Project tooling (`.claude/`)

Build/maintain procedure lives in skills; bounded sub-tasks delegate to subagents.

- Skills: `/milestone` (verify → curate → commit), `/ingest-source` (prior art → KB),
  `/kb-lint` (KB health), `/run-experiment` (pre-register → run → experiment page), and
  `/validate-gate` — the project-specific gate that proves reading is mandatory (no-text
  RL *fails*, oracle *solves*; refuses PASS otherwise).
- Subagents: `code-reviewer` (correctness review of env/harness diffs — content leakage,
  determinism, harness/metric/gate integrity), `curator` (KB bookkeeping), `paper-reader`
  (deep-read one queued paper → gap verdict + page draft).
- `scripts/publish_check.sh` — depersonalization gate (run in `/milestone`-verify); the
  repo stays public-ready: no personal identity in tracked files except the LICENSE.
- Model delegation: main loop (build/design/decisions) + `code-reviewer` on Opus;
  `curator` + `paper-reader` on Sonnet (bounded bookkeeping / reading).

## Knowledge base — binding rules

`knowledge/` is an agent-maintained wiki run under a context-architecture operating model.
Full conventions: [`knowledge/_schema/SCHEMA.md`](knowledge/_schema/SCHEMA.md); process:
[`knowledge/_schema/PROCESS.md`](knowledge/_schema/PROCESS.md). The short version every
session must follow:

1. **Start from [`knowledge/INDEX.md`](knowledge/INDEX.md)**; load only pages relevant to
   the task (minimum needed context — never bulk-load the wiki). For env-design work,
   `design/requirements.md` is authoritative.
2. **Respect frontmatter**: `status: stub|stale` or `verified: false` pages must not be
   cited as authority. `owner: human` pages (all of `decisions/`, the requirements, schema)
   — propose changes, don't silently rewrite meaning.
3. **Unread material goes to [`knowledge/sources/QUEUE.md`](knowledge/sources/QUEUE.md)**,
   never directly into wiki pages. Ingestion = `/ingest-source`.
4. **Route learnings before ending a session** that produced any: validation outcomes →
   `knowledge/experiments/`, design choices → propose ADR, corrections → fix page + LOG
   entry. Routing table in PROCESS.md.
5. **Append to [`knowledge/LOG.md`](knowledge/LOG.md)** whenever the wiki changed.
6. **Milestone = curate + commit**: after every meaningful unit of work (a build phase done,
   a validation gate cleared), verify (tests/lint) → curate the KB → commit everything. No
   milestone leaves uncommitted changes; no commit carries an uncurated KB.

**Cross-domain handoffs:** read `../commons/CONTRACT.md` before issuing or consuming a requirement/question/decision/status to or from the world-model research domain.

## Code conventions

- Python 3.12, ruff (line length 100, select `E,F,I,UP,B,SIM`), type hints on public APIs.
- Gymnasium interface; deterministic seeds → reproducible (world, rules, manual).
- Modules carry docstrings that link to the relevant `knowledge/` page instead of
  re-explaining the design.
- Every validation run is reproducible: seed, commit hash, and command line recorded in its
  `knowledge/experiments/` page.
