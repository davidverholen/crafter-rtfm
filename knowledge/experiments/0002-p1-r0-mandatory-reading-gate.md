---
status: draft
owner: crafter-rtfm
scope: local
sources: [arxiv:1910.08210, arxiv:2101.07393]
verified: false
last_reviewed: 2026-06-14
---

# 0002: P1 validation gate — R0 ritual achievements make reading mandatory

The critical build milestone (requirements §7 P1): prove the mandatory-reading property is
**real** before continuing. Pre-registered *before* implementing the gate so thresholds
can't be rationalized after seeing numbers (`/validate-gate` discipline).

## Hypothesis

Under **R0 tutorial-gated "ritual" achievements** — each episode defines K hidden
achievements with a fixed name set but a per-episode **randomized trigger** (a short
sequence of primitive actions), described only in that episode's manual — on held-out eval
seeds:

1. a **no-text** policy earns ≈0 tutorial achievements (FAILS — the trigger is
   exploration-proof and re-randomized, so nothing fixed can earn it);
2. an **oracle** policy (reads the structured rules from `info["manual_facts"]`) earns ≈all
   (SOLVES — the task is solvable *with* the information);
3. a **manual-reader** policy (parses the displayed manual text) earns ≈all under the
   `correct` manual and beats no-text;
4. the manual-reader under a **swapped** manual (same achievement names, a different
   episode's triggers) earns ≈0 — a wrong manual *costs* points (grounding, the killer
   test).

Falsifier: no-text earns appreciable score (env design failed — rules obtainable without
reading), or oracle fails (task unsolvable), or swapped ≈ correct (text presence, not
content, drives behaviour).

## Setup

Mechanism `RitualManualSource`: K=3 fixed ritual names, each trigger a length-L=4 random
sequence over Crafter's 17 actions (≈ 83 521 sequences; P(no-text guesses one) ≈
K·L̄ ≈ 3·1.2e-5 per episode). Scripted policies (no training — they bound best-case
behaviour, a stronger argument than one RL run): `OraclePolicy`, `ManualReaderPolicy`,
`NoTextPolicy`. Harness modes `correct/none/swapped/shuffled`. Eval on N=20 held-out seeds.
Score = fraction of the episode's tutorial achievements earned, averaged over seeds.

Pre-registered pass thresholds (fraction of possible):

- oracle(correct) ≥ 0.95  — SOLVES
- no-text(correct) ≤ 0.05  — FAILS  (equivalently manual-reader(none) ≤ 0.05)
- manual-reader(correct) ≥ 0.95  AND  ≥ no-text + 0.50  — reading works + beats no-text
- manual-reader(swapped) ≤ 0.05  — wrong manual costs points
- reading-necessity = mr(correct) − mr(none) ≥ 0.90
- grounding = mr(correct) − mr(swapped) ≥ 0.90

PASS = all six hold. Seeds, command line, and `git rev-parse --short HEAD` recorded below
at run time.

## Result

Ran `crafter_rtfm.grounding_report(seeds=range(100,120))` (N=20 eval seeds, K=3 rituals,
L=4, small world area=(16,16) — the R0 mechanism is world-size-independent, so this is the
cheap-but-equivalent gate). Wired as the permanent CI assertion
`tests/test_r0_rituals.py::test_p1_mandatory_reading_gate`. Recorded at the P1 milestone
commit (see LOG). Scores = fraction of the episode's tutorial achievements earned, mean over
seeds:

| measurement | value | pre-registered threshold | pass |
|---|---|---|---|
| oracle(correct) — SOLVES | **1.00** | ≥ 0.95 | ✅ |
| no-text(correct) — FAILS | **0.00** | ≤ 0.05 | ✅ |
| reader(correct) — reading works | **1.00** | ≥ 0.95 | ✅ |
| reader(correct) − no-text | **1.00** | ≥ 0.50 | ✅ |
| reader(none) — FAILS | **0.00** | ≤ 0.05 | ✅ |
| reader(swapped) — wrong manual costs points | **0.00** | ≤ 0.05 | ✅ |
| reading-necessity = correct − none | **1.00** | ≥ 0.90 | ✅ |
| grounding = correct − swapped | **1.00** | ≥ 0.90 | ✅ |

**GATE PASSES — all six thresholds met.** Independent code review (300-seed trace, 15× N)
confirmed the separation is earned through three distinct information channels (oracle reads
`info` facts, reader reads only `obs["manual"]`, no-text reads neither), with zero leakage
and zero accidental swapped/no-text successes over 900 ritual slots.

## Lesson

The mandatory-reading property is **real** for R0 ritual achievements: with per-episode
randomized triggers, reading is information-theoretically required (the trigger is absent
from the no-text observation), and a wrong manual actively misleads (swapped/shuffled → 0).
Build continues past the critical gate.

Two design choices proven out, now load-bearing for later phases:
- **Scripted policies bound best-case behaviour**, a stronger gate than one RL run — no-text
  earning 0 bounds *every* no-text learner. Learned baselines (EMMA, LDD) remain P4, and
  must clear this same harness.
- **Harness mode changes only the displayed text; the TRUE rules always score.** This is
  what makes swapped/shuffled cost points and is the invariant every future mechanism
  (R1 recipes, R2 referents) must preserve — see [[env-architecture]].

Caveat to revisit: R0 triggers are pure action sequences (world-independent), chosen to
stand up the harness + gate cheaply. They don't yet exercise Crafter's rich world — that
is the **immediate enrichment** (world-conditioned triggers: "drop wood on stone at night,
then sleep"), and is where the "rich-world" half of the gap-claim gets earned. The harness,
metrics, scoring, and baselines built here carry over unchanged.

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[env-architecture]] · [[rtfm-zhong-2020]] ·
[[messenger-emma-hanjie-2021]] · [[0001-verify-gap]]
