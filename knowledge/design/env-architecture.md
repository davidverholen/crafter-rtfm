---
status: draft
owner: crafter-rtfm
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# Env architecture (the seams P1+ must respect)

How the `crafter_rtfm` package is structured and the load-bearing invariants the
mandatory-reading mechanisms (R1+) and the harness build on. Implemented at P0
(`src/crafter_rtfm/`); this page is the durable synthesis behind the code.

## Module map

- `manual.py` — `Manual(text, facts)` dataclass + the `ManualSource` protocol
  (`generate(rng) -> Manual`, `render_facts(facts, rng) -> str`). `DummyManualSource` is the
  P0 placeholder. R2 (referents), R3 (dynamics) become new `ManualSource` impls behind the
  same protocol. `MANUAL_CHARSET` = printable ASCII for the gym `Text` space.
- `rituals.py` — **R0** tutorial-gated hidden achievements: `RitualManualSource` (fixed
  names, per-episode randomized action-sequence triggers), `newly_completed` (suffix
  detection), `parse_manual` (text→triggers, the reader's eyes), `shuffle_rituals`.
- `world_rituals.py` — **R0 world-conditioned** (rich-world): a randomized gesture performed
  while a randomized `{facing, time}` world context holds; precondition checked at the
  gesture's first action; `snapshot`/`satisfies`/`stage` read & arrange Crafter state.
  Validation gate uses env-**staging** (confound-free A/B, no scripted player); the no-text
  floor rests on gesture entropy (not window-limiting).
- `recipes.py` — **R1 randomized recipes** (canonical read-to-learn-dynamics): a scrambled
  recipe = required input multiset (held resources, counts) + a randomized craft-action
  procedure; same precondition/staging/harness shape as world (inventory-count snapshot).
  Mechanisms `world_rituals`/`recipes` share the env's `_CTX_MECHANISMS` registry (snapshot /
  detect / stage / shuffle dispatch); `rituals` is the action-only special case.
- `env.py` — `CrafterRTFMEnv(gymnasium.Env)` wraps `crafter.Env`; `ManualMode` enum is the
  full harness (`CORRECT`/`NONE`/`SWAPPED`/`SHUFFLED`); hosts ritual detection + tutorial
  scoring in `info`.
- `harness.py` — the first-class grounding API: `grounding_report`/`evaluate`/`run_episode`
  + scripted baselines `OraclePolicy`, `ManualReaderPolicy`, `NoTextPolicy`; metrics
  reading-necessity & grounding. Torch-free (ADR 0001).
- `__init__.py` — public API + gymnasium registration (`CrafterRTFM-P0-v0`,
  `CrafterRTFM-R0-v0`).

## Invariant 1 — the leakage boundary (the cardinal one)

The structured ground-truth (`Manual.facts`) travels **only in `info`**, never in the
observation. The observation carries `image` + the rendered manual **`text`** (or `""` in
`NONE` mode). So the only channel that can reveal this episode's rules to a policy is the
rendered text — exactly the channel the harness ablates. The oracle baseline reads
`info["manual_facts"]` directly; a no-text/`NONE` agent gets neither text nor facts. With R0 rituals the `facts` are
non-empty and the leakage surface is the **text rendering**, not the plumbing — see
[[read-to-learn-dynamics]]. (`test_facts_not_in_observation` guards this.)

## Invariant 2 — single entropy source → reproducible (world, rules, manual)

`reset(seed=s)` pins Crafter's base seed (and resets its episode counter) so world gen —
`hash((seed, episode))` inside Crafter — reproduces. The manual rng is derived from the
**same** `(base seed, episode)` via `np.random.default_rng([seed, episode])`, so the manual
reproduces in lockstep with the world. R1+ manual sources MUST draw from **this** rng, not
`self.np_random`, or seeded and unseeded resets desync from the world. Unseeded construction
passes `seed=None` to Crafter so each env samples an independent world tape (a fixed base
would replay one frozen tape across processes and bias unseeded evals).
`default_rng([int, int])` is chosen over builtin `hash` of non-int objects because the latter
is process-salted and would break cross-process reproducibility.

## Invariant 3 — gymnasium contract

Old-gym 4-tuple → 5-tuple: Crafter sets `info["discount"] = 1 - float(dead)`, so
`terminated = dead`, `truncated = (done and not dead)` (length reached). Obs space:
`Dict{image: Box(H,W,3 uint8), manual: Text(min_length=0, charset=printable)}` — `min_length=0`
admits the empty `NONE`-mode string. Passes gymnasium `check_env`.

## Built so far

- **P0**: gym `Dict{image, manual}` wrapper + dummy manual.
- **R0 + harness (the P1 gate)**: action-sequence ritual achievements, all four
  `ManualMode`s, the first-class harness API, scripted oracle/reader/no-text baselines, the
  passing validation gate ([[0002-p1-r0-mandatory-reading-gate]]).
- **R0 world-conditioned (rich-world) + the staged gate**: triggers tied to Crafter world
  state, env-staging for a confound-free gate ([[0003-r0-world-conditioned-staged-gate]]).
- **R1 randomized recipes + the staged gate**: the canonical read-to-learn-dynamics mechanism
  (scrambled crafting recipes) ([[0004-r1-randomized-recipes-staged-gate]]).

- **Learnable stub (`baselines/`, torch-isolated optional extra)**: a thin pointer reader
  trained by BC from text only; proves a *learner* grounds and follows the swapped manual
  ([[0005-learnable-stub-swap-following]]). The env exposes `info["displayed_facts"]` (the shown
  manual's facts) so the harness can measure `swap_follow_rate`. Core never imports `baselines/`
  (guarded by `tests/test_core_quarantine.py`).

## Planned extension points (not yet built — deferred to the consumer per [[roadmap]])

- **Rich-world solvability of the UNSTAGED world/recipe tasks**: the agent reaching the
  condition / gathering the scrambled inputs itself — belongs to learned baselines, not a
  scripted navigator ([[0003-grounding-metric-and-unstaged-task-are-first-class]]).
- **Serious learned baselines (EMMA/LDD), R2 referent-swap-on-a-learner, breadth/packaging** —
  await the consumer (world-model) surfacing concrete needs.
- **Mechanisms (R1 recipes / R2 referents / R3 dynamics)**: new `ManualSource`s + matching
  env-rule overrides that the manual faithfully describes. Open question: overrides as a
  wrapper vs. patched Crafter objects — keep the core framework-agnostic regardless.
- **Learned baselines (P4)**: EMMA, LDD — must clear this same harness; an LDD agent's score
  should collapse under swapped (free check that its grounding is real).

## Open questions

- Non-square frames are rejected for now (Crafter renders square); revisit only if a
  mechanism needs it.
- Where exactly the env-rule overrides live (a wrapper vs. forking Crafter objects) is a
  P1 decision — keep the env core framework-agnostic regardless (ADR 0001).

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[0001-build-on-crafter-not-craftax]] ·
[[0001-verify-gap]]
