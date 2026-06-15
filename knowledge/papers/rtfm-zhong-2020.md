---
status: current
owner: crafter-rtfm
scope: shared
sources: [arxiv:1910.08210]
verified: true
read_state: read
last_reviewed: 2026-06-14
---

# RTFM (Zhong et al. ICLR 2020) — Generalising to New Environment Dynamics via Reading

> The paradigm namesake and crafter-rtfm's direct design ancestor: text = the **rules**
> of this episode. Genuine read-to-learn-dynamics — but a tiny symbolic grid. Does **not**
> fill our gap (fails world-richness).

## What it is

Task = **R**ead **t**o **F**ight **M**onsters: a procedurally generated **symbolic text
grid-world** (6×6 train, 10×10 eval). Each episode emits a **document** stating that
episode's dynamics — which *modifiers* beat which *elements*, which *monsters* belong to
which *teams* — plus a **goal** naming the target team. The agent must jointly reason over
goal + document + observation. Observations are **textual cell descriptions** (e.g.
`fire goblin`), **not pixels**. Baseline model: **txt2π** using **FiLM²** (bidirectional
feature-wise linear modulation). Code: github facebookresearch/RTFM.

## Why it matters here

The cleanest existing instance of our target distinction: the **document is the RULES**
(read-to-learn-dynamics), cleanly separated from the **goal** (instruction-following).
Dynamics are randomized per episode with **train/eval referent disjointness** — "no
monster-team-modifier-element assignments shared between train and eval" — so memorization
provably fails and reading is mandatory. This is exactly the pressure crafter-rtfm's P1
gate must reproduce; RTFM's large human-vs-model gap pre-validates it as hard-but-solvable.

## Gap verdict

- Rich pixel/Crafter-class world? **NO** — small symbolic text grid (6×6/10×10), tiny
  entity vocabulary, no terrain/crafting-tree/resource-gathering. **This is the axis we
  differ on.**
- Mandatory read-to-learn-DYNAMICS? **YES** — per-episode randomized dynamics in the
  document; train/eval disjoint; genuine read-to-learn, not instruction-following.
- Framework-agnostic? **PARTIAL/NO** — env generator standalone, but coupled to a specific
  PyTorch/IMPALA + txt2π baseline; no framework-neutral grounding-verification harness.
- **Fills our gap? NO** — fills the dynamics-reading axis, fails world-richness, partial on
  framework. crafter-rtfm = RTFM's reading pressure transplanted into a rich pixel world
  with a framework-agnostic harness.

## What to steal

- **Three-way decomposition**: goal × document × observation. Keep goal-text (*what*)
  separate from rules-text (*how*) so tutorial-gated points isolate grounding.
- **Randomization protocol**: per-episode referent/dynamics randomization + **train/eval
  assignment disjointness** → memorization fails. Map onto randomized recipes,
  hidden-achievement triggers, sprite↔material referents. (This is our P1-gate argument.)
- **Rock-Paper-Scissors stage**: minimal fixed-goal, cyclic-dynamics document ("a beats b,
  b beats c, c beats a") — ideal first R1 recipe / smoke test before the full tech tree.
- **txt2π / FiLM²** as the reference manual-conditioned baseline ("must beat no-text").
- **Curriculum axes**: size (6×6→10×10), stationarity (`dyna`/moving entities), grouping
  (`groups`), naturalness (templated→`_nl`). RTFM's held-out-dynamics test is the analogue
  of our none/swapped/shuffled harness modes.

## Open questions

- In a rich pixel world some dynamics ARE discoverable by exploration; crafter-rtfm must
  hide triggers so exploration alone can't unlock them (RTFM sidesteps this — its dynamics
  are non-observable except via the document).
- Does our single per-episode manual need RTFM's explicit goal/rules split to keep
  tutorial-gated points unfakeable?
- Port FiLM²/txt2π as our reference conditioned baseline, or a simpler text-conditioned
  policy over a pixel CNN trunk?

## Links

[[requirements]] · [[read-to-learn-dynamics]] · sibling grid env
[[messenger-emma-hanjie-2021]] · unified in [[silg-zhong-2021]] · method
[[ldd-zhong-2022]] · contrast [[craftext-2025]].
