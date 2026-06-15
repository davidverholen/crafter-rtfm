---
status: draft
owner: crafter-rtfm
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# 0007: Reading-gated dense shaping — breaking the one_shot ignition deadlock

Handoff HO-0007@commons: `one_shot` (HO-0006 / [[0006-vision-reading-necessity-one-shot]]) made
reading mandatory but the reward too sparse for a from-scratch learner to *ignite* (world-model:
~2–6 tutorial events / 60 episodes → ~0; no gradient toward reading). Required: a training-time
shaping signal that gives a dense gradient **correlated with reading**, **without** reopening the
within-episode search leak (property 2, the load-bearing one).

## Design

`CrafterRTFMEnv(reading_shaping_coef=c)`: a dense per-step reward `+c` each time the agent's action
advances (in order) through the **DISPLAYED** manual's gesture. It is:

- **Reading-gated.** The displayed gesture is carried only by the manual text (≈chance from
  vision/world, [[0006-vision-reading-necessity-one-shot]]), so the only way to climb is to read
  it. A no-text/search policy advances only by chance and cannot increase shaping without reading.
- **Separate from the achievement.** Shaping never enters detection; the achievement stays
  `one_shot`, scored vs the TRUE facts. So shaping cannot grant the achievement (no search leak) and
  cannot inflate the eval metric.
- **Annealable / off at eval.** `reading_shaping_coef` is public and settable; eval runs with it = 0,
  so the honest bar (`one_shot` + `swap_follow` + `correct−none` on held-out `splits`) is unchanged.

## Result

Per-episode shaping reward (coef=1.0, staged, one_shot), 20 held-out eval seeds:

| policy / mode | L=1 | L=2 | meaning |
|---|---|---|---|
| reading-follower (reads text, repeats displayed gesture) | **20.0** | **20.0** | DENSE (vs the single terminal bonus) |
| cycler / search (correct) | 1.0 | 1.0 | chance floor — cannot climb without reading |
| no-text (none) | 0.0 | 0.0 | nothing to read → no shaping |
| **reader / search ratio** | **20×** | **20×** | the gradient points at reading |

- **Search-proof**: under shaping + one_shot (L=2), `SearchPolicy` tutorial score = **0.00** — the
  shaping does NOT reopen the HO-0006 leak (the achievement is unchanged).
- **Honest**: coef=0 → every-step `info["reading_shaping"]` = 0; oracle tutorial score = 1.0 with
  coef ∈ {0,1} (shaping never changes the achievement). Reproducible by seed.

Gate: `tests/test_r1_reading_shaping.py`. **Properties PASS.**

## Lesson

The reward density a from-scratch reader needs can be supplied *without* loosening the
search-proof achievement, by rewarding the **displayed manual's gesture per-step** as a separate,
annealable component. Because that target is reading-only-decodable (⊥ vision/world), the gradient
is reading-correlated by construction: a cycler is pinned at the chance floor (1.0) while a reader
climbs 20× — so an agent that ascends shaping must be reading. The achievement stays `one_shot`, so
the honest eval is untouched.

What this experiment does NOT show (it is world-model's acceptance, not the env's): that an actual
from-scratch RL agent *ignites* (reward climbs during training) and *reads* on the honest eval
(`swap_follow` rises, `swapped ≪ correct`). The env delivers the dense reading-correlated gradient +
the property proofs; world-model trains under `reading_shaping_coef` (annealed → 0) and confirms
ignition + genuine reading, guarding the reject case (correct climbs but `swap_follow` stays ≈ 0).

Recommended use: train on `make_recipe_env(CORRECT, length=1, one_shot=True,
reading_shaping_coef=c)` with `c` annealed to 0; optionally use `reward=False` + the `info`
breakdown (`tutorial_*`, `reading_shaping`) to isolate the reading signal from base-Crafter reward.

## Links

[[requirements]] · [[rung4-env-api]] · [[0006-vision-reading-necessity-one-shot]] ·
[[0004-r1-randomized-recipes-staged-gate]] · [[env-architecture]]
