---
status: draft
owner: agent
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
  (`generate(rng) -> Manual`). `DummyManualSource` is the P0 placeholder. R1 (recipes),
  R2 (referents), R3 (dynamics) become new `ManualSource` implementations behind the same
  protocol. `MANUAL_CHARSET` = printable ASCII for the gym `Text` space.
- `env.py` — `CrafterRTFMEnv(gymnasium.Env)` wraps `crafter.Env`; `ManualMode` enum is the
  P0 slice of the harness (`CORRECT`, `NONE`).
- `__init__.py` — public API + gymnasium registration (`CrafterRTFM-P0-v0`).

## Invariant 1 — the leakage boundary (the cardinal one)

The structured ground-truth (`Manual.facts`) travels **only in `info`**, never in the
observation. The observation carries `image` + the rendered manual **`text`** (or `""` in
`NONE` mode). So the only channel that can reveal this episode's rules to a policy is the
rendered text — exactly the channel the harness ablates. The oracle baseline reads
`info["manual_facts"]` directly; a no-text/`NONE` agent gets neither text nor facts. When
`facts` becomes non-empty at R1, the leakage surface is the **text rendering**, not the
plumbing — see [[read-to-learn-dynamics]]. (`test_manual_facts_in_info_not_obs` guards this.)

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

## Planned extension points (not yet built)

- **Harness (P1, §3.5)**: `ManualMode` grows `SWAPPED` (a valid-format manual from a
  *different* episode) and `SHUFFLED` (this episode's facts permuted). Both need real
  per-episode `facts`, so they arrive with R1. The harness becomes a first-class API
  computing reading-necessity = score(correct)−score(none) and grounding =
  score(correct)−score(swapped).
- **Mechanisms (P1–P3)**: R1/R2/R3 `ManualSource`s + the matching env-rule overrides
  (randomized recipes / referents / dynamics) that the manual faithfully describes.
- **Baselines (P4)**: no-text RL, EMMA, LDD, oracle (reads `info["manual_facts"]`).

## Open questions

- Non-square frames are rejected for now (Crafter renders square); revisit only if a
  mechanism needs it.
- Where exactly the env-rule overrides live (a wrapper vs. forking Crafter objects) is a
  P1 decision — keep the env core framework-agnostic regardless (ADR 0001).

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[0001-build-on-crafter-not-craftax]] ·
[[0001-verify-gap]]
