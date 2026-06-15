---
status: current
owner: crafter-rtfm
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# Rung-4 env-API surface (handoff HO-0005)

The interface the world-model rung-4 consumer (a manual-conditioned reading-to-learn-dynamics
agent) needs from crafter-rtfm, mapped to concrete API. Answers HO-0005@commons. The consumer's
success metric is **swap-following on held-out manuals**, so this surface makes that measurable.

## Item-by-item

**1. Manual as RAW TEXT in the observation, fixed for the whole episode — ✅ exists.**
`obs["manual"]` is the raw manual **string** (gymnasium `Text` space; no pre-tokenization). It is
computed once at `reset()` and returned unchanged every `step()` within the episode. Verified by
`tests/test_rung4_api.py` and `tests/test_p0_env.py`. Source: [`env.py`](../../src/crafter_rtfm/env.py) `_obs`.

**2. Episode ground-truth rule in `info` (privileged — NOT in obs) — ✅ exists.**
`info["manual_facts"]` is this episode's machine-readable rule (`{"mechanism", "rituals": {name:
spec}, "tutorial_bonus"}`), present in `info`, never in the observation (analogous to Crafter's
`info["semantic"]`/`["inventory"]`). `info["displayed_facts"]` additionally gives the *shown*
manual's facts (== true facts in `correct`; the swapped/shuffled episode's facts otherwise) — for
offline swap-follow diagnostics. The leakage boundary is a hard invariant
([[env-architecture]]), guarded by `test_*_facts_not_in_observation`.

**3. Four-mode harness as a programmatic eval API — ✅ exists.**
`ManualMode` = `correct | none | swapped | shuffled`; build an env in any mode with
`make_recipe_env(mode, …)` / `make_world_env(mode, …)` / `make_env(mode, …)` (or
`CrafterRTFMEnv(manual_source=…, manual_mode=…)`). Run + score: `run_episode`, `evaluate`,
`grounding_report`/`recipe_grounding_report`/`world_grounding_report` (reading-necessity &
grounding), and `swap_follow_rate(env, policy, seeds, length)` — the swap-following measurement.
Note: `shuffled` permutes the name→rule mapping, so it only differs from `correct` when
`n_recipes`/`n_rituals` ≥ 2 (with one achievement there is nothing to derange); the swap-following
signal uses `swapped`, which differs at K=1.

**4. Explicit train/test config splits (held-out manuals) — ✅ built (new).**
[`splits.py`](../../src/crafter_rtfm/splits.py): `split_seeds(mechanism, "train"|"eval", n)` returns
seeds whose episode rule hashes into that split. The split is by **rule content** (not seed
range), so train and eval configs are **disjoint by construction** — an eval-bucket recipe can
never appear in training even if two seeds collide on the same rule. `config_at(mechanism, seed)`
gives the exact rule the env produces at `reset(seed)` (env uses `default_rng([seed, 1])`);
`config_space_estimate(mechanism)` reports distinct configs (R1 ≈ no collisions in 2000 seeds —
space ≫ any training set, so generalization to unseen manuals is a real test). Mechanisms:
`"r0"`, `"r0world"`, `"r1"`. Usage: reset the env with `split_seeds(...,"train")` to train,
`split_seeds(...,"eval")` to evaluate on held-out manuals.

**5. Per-mechanism "no-text provably fails" guarantee + gate pointer — ✅ R0World, R1; ⚠ R2 not built.**
- **R0World**: gate `tests/test_r0_world.py::test_world_conditioned_staged_gate`, record
  [[0003-r0-world-conditioned-staged-gate]] — staged no-text = 0.00.
- **R1**: gate `tests/test_r1_recipes.py::test_r1_recipe_staged_gate`, record
  [[0004-r1-randomized-recipes-staged-gate]] — staged no-text = 0.00.
- **R2 (referent swap): NOT YET BUILT** (deferred, [[roadmap]]). It is not usable for rung-4
  until built. If rung-4 needs R2, open a new requirement handoff; this surface covers the two
  built+gated mechanisms.

**For VISION / adaptive (RL) consumers — use `one_shot=True` (HO-0006).** The staged gates above
prove no-text fails only against a *non-adaptive* scripted policy. An adaptive agent can
brute-force a short trigger from the within-episode reward (staged precondition persists +
unlimited attempts), so at small gesture lengths a vision+text RL agent solves *without reading*.
The fix: `CrafterRTFMEnv(..., one_shot=True)` — the tutorial opportunity is forfeit after the first
gesture-length window, so the agent gets one attempt and reading is the only way to act correctly.
Verified (`tests/test_r1_vision_safe.py`, record [[0006-vision-reading-necessity-one-shot]]): the
adaptive `harness.SearchPolicy(none)` drops 0.70 → 0.00 under `one_shot` (length-2), while
oracle/reader still solve and follow swaps; the gesture is ~chance-predictable from the staged
state (not a static visual tell). **Recommended rung-4 config: `make_recipe_env(mode,
one_shot=True, length=2)`.**

**Training-time reading-gated shaping (HO-0007) — for IGNITION under `one_shot`.** `one_shot`'s
single scored attempt is too sparse for a from-scratch learner to bootstrap reading.
`CrafterRTFMEnv(reading_shaping_coef=c)` adds a dense per-step reward `+c` for advancing through
the DISPLAYED manual's gesture — reading-gated (the gesture is ⊥ vision/world; a cycler is pinned
at the chance floor while a reader climbs 20×), separate from the achievement (search-proof,
never inflates eval), and annealable (`env.reading_shaping_coef` is public/settable; eval uses 0).
`info["reading_shaping"]` breaks it out; use `reward=False` to isolate the reading signal from base
Crafter reward. Record: [[0007-reading-shaping-ignition]]; gate `tests/test_r1_reading_shaping.py`.
Recommended ignition config: `make_recipe_env(CORRECT, length=1, one_shot=True,
reading_shaping_coef=c)`, anneal `c → 0`, then evaluate on held-out `one_shot` with shaping off.

**6. Reproducibility by seed — ✅ exists.**
`reset(seed=s)` reproduces world, rule, and manual deterministically (single entropy source,
[[env-architecture]] invariant 2); `config_at` is the standalone seed→rule function. Verified by
`test_rung4_api.py`.

## Acceptance smoke (HO-0005)

`tests/test_rung4_api.py` runs an episode in **each of the four modes** against the documented
train/test split and asserts the obs/info contract, content-disjointness, reproducibility, and a
large config space. world-model runs its own smoke on its side to accept.

## Links

[[requirements]] · [[env-architecture]] · [[roadmap]] ·
[[0003-r0-world-conditioned-staged-gate]] · [[0004-r1-randomized-recipes-staged-gate]]
