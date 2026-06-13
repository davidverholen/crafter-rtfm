# Knowledge Base Log

Append-only. Entry format: `## [YYYY-MM-DD] <ingest|query|lint|curation> | <title>`

## [2026-06-14] curation | repo bootstrapped

Scaffold + requirements + knowledge base for **crafter-rtfm** created. The
context-architecture KB was re-instantiated from the world-model sibling project
(Karpathy LLM Wiki structure × Context Architecture operating model): `_schema/`
(SCHEMA + PROCESS + 3 templates), `INDEX`, this `LOG`, `sources/QUEUE`, `decisions/`,
`design/`, and empty `concepts/` + `experiments/` placeholders.

Requirements seeded from the authoring world-model project's grounding-env spec into
`design/requirements.md` (the canonical source of truth): a read-to-learn-dynamics
grounding benchmark on Crafter — mandatory-reading mechanisms (R1 randomized recipes /
R2 referent-swap / R3 hidden dynamics), faithful manual generation, the verification
harness (correct/none/swapped/shuffled + reading-necessity & grounding metrics, the
differentiator), the gym `Dict{image,manual}` interface, baselines (no-text RL, EMMA,
LDD, oracle), and the phased build with the **P1 validation gate** (no-text RL must fail,
oracle must solve).

Seed ADR 0001 (proposed): build on the original Crafter (PyTorch/gym, framework-agnostic)
over Craftax/JAX, since CrafText is JAX and the env core must stay DL-framework-free.

Prior art queued (verify-gap-first gate, before any env code): CrafText, RTFM,
Messenger/EMMA, SILG, Language Dynamics Distillation. Key distinction recorded in the
QUEUE: instruction-following (text = goal) vs reading-to-learn-dynamics (text = rules,
OUR target). Env not yet implemented — this is SPEC/scaffold stage.

## [2026-06-14] curation | goal sharpened (tutorial-gated hidden achievements) + license corrected

The maintainer reiterated the core goal: extend Crafter with ADDITIONAL achievements that are
hidden from pure exploration but unlockable ONLY by reading a per-episode tutorial -> tutorial
points are a direct, unfakeable grounding signal. Added as the HEADLINE mechanism R0 in
requirements.md (with the critical per-episode-randomization rule: triggers must vary each
episode or the agent memorizes once and stops reading); led the Purpose, README, and CLAUDE
mission with it. LICENSE corrected to a legally-clean dual-copyright MIT: retains Crafter (c)
2021 Danijar Hafner (MIT requires it for derivatives) + adds (c) 2026 the crafter-rtfm
author for crafter-rtfm. Crafter verified MIT from the installed package.

## [2026-06-14] curation | milestone: Phase-0 build tooling

Built this project's own skills + subagents (`.claude/`) before any env code, tailored to
a benchmark-env *build* project (adapted from the world-model sibling's research-training
tooling). Skills: `/milestone` (verify → curate → commit), `/ingest-source`, `/kb-lint`,
`/run-experiment`, and the project-specific `/validate-gate` (runs the mandatory-reading
ablation — no-text RL must FAIL, oracle must SOLVE — and refuses to report PASS otherwise,
encoding the §7 hard gate as procedure). Subagents: `code-reviewer` (Opus; hunts the
benchmark-specific failure modes — env-content leakage, broken determinism, harness/metric/
gate integrity, framework-agnostic core), `curator` (Sonnet; KB bookkeeping), `paper-reader`
(Sonnet; deep-reads one queued paper → gap verdict + page draft, for fanning out the
verify-gap-first pass). Model-delegation convention recorded in CLAUDE.md.

Supports added: `scripts/publish_check.sh` — a depersonalization gate wired into
`/milestone`-verify (no personal email / home path / hostname / name-outside-LICENSE in
tracked files); the missing `_schema/templates/paper.md` (with a mandatory gap-verdict
section) and `sources/SOURCES.md` registry, both referenced by the ingest flow.

The publish gate immediately caught pre-existing leaks from the bootstrap commit:
sanitized absolute home paths in `docs/kickoff-prompt.md` and a personal name in this
LOG (→ "the crafter-rtfm author"; LICENSE retains it as the MIT carve-out). Verify clean:
ruff passes, publish_check OK, no tests yet (env unbuilt — expected).

Next: Phase 1 — the verify-gap-first literature pass (ingest CrafText, RTFM,
Messenger/EMMA, SILG, LDD via `/ingest-source` + `paper-reader`), then record the gap
finding before any env code.

## [2026-06-14] ingest | verify-gap-first prior-art pass (CrafText, RTFM, Messenger/EMMA, SILG, LDD)

Phase 1 hard gate cleared. Deep-read all five queued sources in full (ar5iv + official
repos), one parallel reader agent each, every arXiv id verified at read time. (Note: the
custom `paper-reader`/`curator` subagents authored last milestone aren't registered until
next session, so this used `general-purpose` agents with the paper-reader contract inlined,
and the bookkeeping was done in the main loop.)

Pages written (all `status: current`, `verified: true`, `read_state: read`):
`papers/craftext-2025`, `papers/rtfm-zhong-2020`, `papers/messenger-emma-hanjie-2021`,
`papers/silg-zhong-2021`, `papers/ldd-zhong-2022`; concept `read-to-learn-dynamics` (the
core distinction + the four mechanisms that make reading provably mandatory). SOURCES.md
registered all five (verified 2026-06-14); QUEUE.md gate marked CLEARED; INDEX updated
(papers, concept, experiment; Wanted-pages cleared).

**Finding (experiment `0001-verify-gap`, the decisive record): gate PASSES — the gap is
real, no reuse/port-and-stop.** No env fills rich-world + mandatory-read-to-learn-DYNAMICS
+ framework-agnostic at once: where text = rules (RTFM, Messenger) the world is a small
symbolic grid; where the world is rich (CrafText/Craftax, ALFWorld, Touchdown) text = a
goal (and SILG further symbolizes everything). SILG's authors name "a visually rich
multi-environment grounding benchmark" as future work — crafter-rtfm's mandate. Designs/
baselines stolen and recorded: per-episode randomization + train/eval referent disjointness
+ co-occurrence neutrality (R1/R2); RTFM Rock-Paper-Scissors minimal unit; EMMA + LDD +
oracle + no-text as the baseline set (Messenger anchors: oracle ≈96%, no-grounding floor
≈0–2%). `0001-verify-gap` is `owner: human`/`draft` pending the maintainer's review.

Next: P0 — wrap Crafter as a gym `Dict{image, manual}` env with a dummy manual, end to end.
