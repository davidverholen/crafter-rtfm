---
status: draft
owner: crafter-rtfm
scope: local
sources: [arxiv:1910.08210, arxiv:2101.07393]
verified: false
last_reviewed: 2026-06-14
---

# 0003: World-conditioned R0 + env-staged validation gate

Enriches R0 so triggers are **world-conditioned** — a gesture performed while a Crafter
world condition holds (e.g. "while facing stone by night, perform `place_plant` `sleep`
`noop`"). This earns the "rich-world" half of the gap claim. The validation gate uses
**env-staging** (per the consumer/world-model steer): the env deterministically arranges the
precondition for BOTH the oracle and the no-text agent, so the only variable between solve
and fail is manual access — a confound-free A/B that needs no scripted Crafter player.

The full (unstaged) task keeps world-conditioning end to end (the agent must reach the
condition itself); that rich-world *solvability* is demonstrated by learned baselines (P4),
not a scripted navigator.

## Hypothesis

With a world-conditioned ritual (K=1, gesture length L=3 over the 13 non-move actions, a
randomized `{facing, time}` context), on held-out eval seeds, **with the precondition staged
identically for every policy**:

1. oracle (reads facts, performs the gesture) earns the achievement (SOLVES);
2. no-text (staged identically, guesses) earns ≈0 (FAILS) — the discriminating bit is the
   randomized gesture, which lives only in the manual;
3. manual-reader (parses the displayed gesture) solves under `correct`, beats no-text;
4. manual-reader under `swapped` earns ≈0 (wrong gesture → wrong actions).

The documented staging caveat, explicitly tested: staging must NOT prime the state so that random play
trips the achievement. The no-text floor is measured **with staging applied to it too**; if
it exceeds 0.05 the gesture is not specific enough (lengthen L).

**Floor rationale (corrected after review):** the no-text floor rests on **gesture entropy**
(|13 non-move actions|^L), NOT on the precondition being only briefly true. Under staging a
*persistent* condition (a static faced tile, daytime) can hold on every step, so
window-limiting is not a floor guarantee — L must scale if the gesture vocab shrinks or the
condition is made more persistent. A second leak was closed: the player spawns facing grass by
day, so `grass` is excluded from the facing vocab — otherwise a `{facing: grass, time: day}`
requirement would be trivially true at spawn, leaking *unstaged* episodes to a non-reading
agent.

## Setup

`world_grounding_report(seeds, n_rituals=1, length=3, stage=True)` over N=20 held-out seeds,
small world (area 16×16; the mechanism is world-size-independent). Detection: the gesture's
action suffix matches AND the world context held at the gesture's first action (precondition
semantics, robust to mid-gesture mutation). Staging sets `daylight`, the faced tile, and/or
inventory before the first step. Wired as CI assertion
`tests/test_r0_world.py::test_world_conditioned_staged_gate`.

Pre-registered pass thresholds (fraction of possible):

- oracle(correct) ≥ 0.95 — SOLVES
- no-text(correct, **staged**) ≤ 0.05 — FAILS even with the precondition handed to it
- manual-reader(correct) ≥ 0.95 AND ≥ no-text + 0.50
- manual-reader(none) ≤ 0.05
- manual-reader(swapped) ≤ 0.05
- reading-necessity ≥ 0.90, grounding ≥ 0.90

PASS = all hold.

## Result

Ran `crafter_rtfm.world_grounding_report(seeds=range(100,120))` (N=20, K=1, L=3, staged,
area 16×16). Wired as CI assertion
`tests/test_r0_world.py::test_world_conditioned_staged_gate`. Scores = fraction of the
episode's tutorial achievements earned, mean over seeds:

| measurement | value | threshold | pass |
|---|---|---|---|
| oracle(correct) — SOLVES | **1.00** | ≥ 0.95 | ✅ |
| no-text(correct, **staged**) — FAILS | **0.00** | ≤ 0.05 | ✅ |
| reader(correct) | **1.00** | ≥ 0.95 | ✅ |
| reader(correct) − no-text | **1.00** | ≥ 0.50 | ✅ |
| reader(none) | **0.00** | ≤ 0.05 | ✅ |
| reader(swapped) | **0.00** | ≤ 0.05 | ✅ |
| reading-necessity | **1.00** | ≥ 0.90 | ✅ |
| grounding | **1.00** | ≥ 0.90 | ✅ |

**GATE PASSES — all thresholds met.** Independent review traced one seed through
correct/swapped/no-text and confirmed the separation is earned (not a staging artifact): the
no-text floor is 0 *with staging applied to it*, resting on gesture entropy. Companion test
`test_staging_is_required` confirms the unstaged oracle scores **0.0** (the world condition is
not satisfiable by standing still — so the gate's solve is staging-enabled and the unstaged
task genuinely requires reaching the condition).

## Lesson

World-conditioned R0 holds the mandatory-reading property in a **rich-world** setting: the
achievement ties a randomized gesture to a perceivable Crafter condition, and reading is still
required (no-text = 0 even when handed the precondition). The **env-staging**
strategy works exactly as intended — a confound-free A/B (oracle vs no-text differ only in
manual access) without any scripted Crafter player.

Two review-surfaced corrections, now load-bearing:
- The no-text floor is guaranteed by **gesture entropy**, not by the precondition being
  transient. Document L as the floor's guarantee; scale it if persistence/vocab changes.
- **Spawn-context leak**: any context trivially true at spawn (facing grass by day) would leak
  unstaged episodes. The generator must never emit the spawn context — enforced by excluding
  `grass` from the facing vocab and asserted structurally in the test.

The rich-world *solvability* of the unstaged task (the agent reaching the condition itself) is
the next thing to demonstrate, and belongs to learned baselines (P4), not a scripted oracle.

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[env-architecture]] ·
[[0002-p1-r0-mandatory-reading-gate]] · [[rtfm-zhong-2020]] · [[messenger-emma-hanjie-2021]]
