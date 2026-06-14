---
status: current
owner: human
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# Roadmap & sequencing — build to "scientifically complete + self-validated", then pause

The strategic frame for crafter-rtfm, set by the consumer (world-model) maintainer, 2026-06-14.

## Why the env is validated, not shelved

Today's world-model results confirmed (three ways) that Crafter's depth wall is
**exploration / credit-assignment bound** — even SOTA cannot explore its way to the deep tech
tree. That is the strongest possible motivation for crafter-rtfm: **reading the recipe is a
fundamentally different route to depth than discovering it.** The env is validated.

## The sequencing truth (lead with this)

The consumer is **not ready to consume crafter-rtfm yet**. world-model is mid-rung-3 on plain
Crafter (score ~2.61%, self-imitation capstone running). Read-to-learn-dynamics is **rung-4+**:
you cannot read-to-learn the dynamics of a game you cannot yet play. So crafter-rtfm should
build to **scientifically complete + self-validated, then pause** — not over-build ahead of a
consumer whose concrete requirements will only crystallize once it actually starts reading
manuals.

## Priority order

1. **R1 — randomized recipes. ✅ DONE (2026-06-14, gate PASSES — [[0004-r1-randomized-recipes-staged-gate]]).**
   The canonical P1 mechanism: per-episode scrambled crafting graph → memorization is
   *structurally* impossible. Upgraded the headline from "two hand-built tricks (R0)" to "the
   dynamics themselves are what you must read." Reused the staging + harness; no new deps.
2. **A minimal learned baseline — quarantined** as an optional extra (`crafter-rtfm[baselines]`,
   torch isolated, never in core or core CI; [[0002-baselines-are-an-optional-torch-isolated-extra]]).
   Needed for credibility (a benchmark with no learner shown reads as "maybe impossible"); the
   serious learned eval is the consumer's job. R2 referent-swap pairs *with* this, since swap
   only truly bites on a learner.
3. **Pause.** Defer R2/R3, breadth (paraphrase/curriculum/vocab knobs), and packaging polish
   until world-model actually uses the env and surfaces concrete needs. Building them now is
   speculative.

## Standing constraints (now spec'd)

- Core stays framework-agnostic; learned baselines are an optional torch-isolated extra
  ([[0002-baselines-are-an-optional-torch-isolated-extra]]).
- Grounding (swapped) is a first-class reported metric; the **unstaged** navigate-to-condition
  task is the rich-world headline — staging is a gate-only device
  ([[0003-grounding-metric-and-unstaged-task-are-first-class]]).

## Links

[[requirements]] · [[env-architecture]] · [[0002-baselines-are-an-optional-torch-isolated-extra]]
· [[0003-grounding-metric-and-unstaged-task-are-first-class]] ·
[[0002-p1-r0-mandatory-reading-gate]] · [[0003-r0-world-conditioned-staged-gate]]
