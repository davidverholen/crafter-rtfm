---
status: draft
owner: crafter-rtfm
scope: local
sources: [arxiv:1910.08210]
verified: false
last_reviewed: 2026-06-14
---

# 0004: R1 randomized recipes + env-staged validation gate

R1 — the canonical read-to-learn-DYNAMICS mechanism (requirements §3.2 R1): the crafting
recipe is **scrambled per episode** and stated only in the manual, so memorization is
structurally impossible. A recipe = a required **input multiset** (held resources, with
counts — "2 stone, 1 coal") plus a randomized **craft procedure** (an ordered sequence of
Crafter craft actions). Earning the recipe achievement requires holding the inputs and
performing the procedure.

## Design note — why a procedure, not a single craft (recorded before building)

A single-craft recipe ("hold the inputs, then `make_X`") cannot gate: there are only 10 craft
actions, so a no-text guess floor is ~1/10 ≫ 0.05, and a richly-staged inventory lets a no-text
agent brute-force by trying every craft. The fix that stays faithful and reuses the proven
staging+harness: the recipe's discriminating content is a randomized **ordered craft
procedure** (the no-text floor rests on the 17-action guess space, ≈1/17^L, which defeats
brute-force), with the input requirement as the precondition.
Per ADR [[0003-grounding-metric-and-unstaged-task-are-first-class]], the *input scramble*
itself ("2 stone not wood") is what the **unstaged** task tests (the agent must gather the
right scrambled inputs) — the staged gate proves reading is mandatory; the manual still states
and the env still enforces the scrambled inputs.

## Hypothesis

With a scrambled recipe (K=1, procedure length L=3 over Crafter's 10 craft actions, randomized
input multiset over 6 resources), on held-out eval seeds, with the inputs **staged**
identically for every policy: oracle SOLVES (≈1), no-text FAILS (≈0, even when handed the
inputs), manual-reader solves under `correct` and beats no-text, manual-reader under `swapped`
≈0. Floor rests on procedure entropy (≈1/9^L), measured WITH staging applied to no-text.

## Setup

`recipe_grounding_report(seeds, n_recipes=1, length=3, stage=True)`, N=20 held-out seeds,
small world. Detection: the craft-procedure suffix matches AND the required inputs were held
at the procedure's first action (precondition semantics; inventory-count snapshot). Staging
gives the recipe's inputs. CI assertion `tests/test_r1_recipes.py::test_r1_recipe_staged_gate`.

**L=3, not L=2 (recorded after a smoke run):** with the inputs staged, the inventory
precondition persists on *every* step (unlike the world mechanism, where moving breaks the
faced-tile context), so a no-text agent gets ~N_steps windows to stumble on the procedure. At
L=2 the measured no-text floor was 0.05 — right on the threshold, not robust. L=3 pushes it to
~1/17³ territory (measured ≈0). This is the recipe analogue of the world gate's floor caveat.

Pre-registered thresholds (fraction of possible): oracle ≥ 0.95; no-text ≤ 0.05;
reader(correct) ≥ 0.95 and ≥ no-text + 0.50; reader(none) ≤ 0.05; reader(swapped) ≤ 0.05;
reading-necessity ≥ 0.90; grounding ≥ 0.90. PASS = all hold.

## Result

Ran `crafter_rtfm.recipe_grounding_report(seeds=range(100,120))` (N=20, K=1, L=3, staged,
area 16×16). CI assertion `tests/test_r1_recipes.py::test_r1_recipe_staged_gate`. Scores =
fraction of tutorial achievements earned, mean over seeds:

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

**GATE PASSES.** At L=2 no-text was 0.05 (on the threshold); L=3 measured 0.00 with a ~5×
theoretical margin (~46 windows × (1/17)³ ≈ 0.009). Review stress-tested the floor across four
held-out seed slices (100–119, 200–219, 500–519, 1000–1019) and 12 no-text guess seeds — all
0.00. Verified Crafter starts with **0** of every input resource, so `test_recipe_staging_is_required`'s
unstaged-oracle = 0.0 is a true structural result (no spurious pre-held inputs).

## Lesson

R1 — the canonical read-to-learn-DYNAMICS mechanism — holds: with a per-episode scrambled
recipe, reading is mandatory (no-text = 0 even handed the inputs), upgrading the headline from
"hand-built R0 tricks" to "the dynamics themselves are what you must read." The world-conditioned
pattern generalized cleanly: a recipe is an inventory-count precondition + a craft-action
procedure, reusing detection/staging/harness unchanged.

Recorded design facts:
- **The procedure carries the entropy, not a single craft** (10 craft actions can't gate). The
  input scramble ("2 stone not wood") is enforced + stated but, per ADR 0003, is what the
  **unstaged** task tests (the agent gathers the scrambled inputs).
- **A staged inventory precondition persists every step** (unlike the world mechanism's
  faced-tile, which a move breaks), so recipes need a longer procedure (L=3) for the same
  no-text floor — the recipe analogue of the world floor caveat.

Per [[roadmap]], next is a **quarantined learnable stub** (`crafter-rtfm[baselines]`), where
the swapped/grounding metric finally bites on a learner — then pause for the consumer.

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[env-architecture]] · [[roadmap]] ·
[[0003-r0-world-conditioned-staged-gate]] · [[0003-grounding-metric-and-unstaged-task-are-first-class]]
· [[rtfm-zhong-2020]]
