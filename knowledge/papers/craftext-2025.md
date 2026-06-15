---
status: current
owner: crafter-rtfm
scope: shared
sources: [arxiv:2505.11962]
verified: true
read_state: read
last_reviewed: 2026-06-14
---

# CrafText (Volovikova et al. 2025) — instruction-following on Craftax

> Our closest neighbour *by world* (Crafter-class, pixel+symbolic) but the opposite
> *task type*: instruction-following (text = a goal), JAX-locked. Does **not** fill our gap.

## What it is

An instruction-following benchmark on **Craftax** (the JAX Crafter): 3,924 NL
instructions / 496 goals across four categories (Building, Conditional, Localization,
Achievement), with paraphrase and new-object generalization splits. Goals are verified by
hand-written **JAX checker functions**; reward = 1 on completion (§4.1, §4.3). Code:
github AIRI-Institute/CrafText.

## Why it matters here

It is the natural *instruction-following pole* to contrast crafter-rtfm's
*read-to-learn-dynamics pole* against, and a source of baselines, splits, and metrics.
The paper itself draws the contrast: unlike RTFM/Messenger, CrafText "does not require
agents to read procedurally generated manuals describing crafting recipes or mechanics."

## Gap verdict

- Rich pixel/Crafter-class world? **YES** — Craftax, pixel (110×130×3) + 512-d symbolic,
  procedural, 19 creatures, 9 floors (§4.3, App. G).
- Mandatory read-to-learn-DYNAMICS? **NO** — text = GOAL. Mechanics are **fixed**; only
  world layout is procedural; no per-episode rule manual. No subset is dynamics-reading;
  all four task families are goal specs over fixed dynamics (§4.1, §4.3).
- Framework-agnostic? **NO** — JAX-locked (checkers in JAX/JIT; §4.3).
- **Fills our gap? NO** — nails world richness, fails the load-bearing dynamics-reading
  axis and the framework axis. Use as closest-neighbour baseline/infra reference, not a
  base to port.

## What to steal

- **Generalization splits**: Train / Test-Paraphrased (reworded goals) / Test-New-Objects
  (novel combinations) (Table 2) — model for our paraphrase + held-out-rule splits.
- **Difficulty tiers** keyed to action-sequence length (Easy/Medium/Hard; App. A).
- **Baseline lineup**: PPO-T (frozen DistilBERT+GRU), PPO-T+ (+GPT-4 planning), FiLM,
  Dynalang (DreamerV3+T5). Best (PPO-T+) only 0.45 train / 0.28 new-objects SR — world is
  hard (Table 2).
- **Metric/protocol**: Success Rate, 50 seeds/instruction. Note: CrafText has **no**
  manual-ablation control (no correct/none/swapped/shuffled) — that absence is precisely
  our differentiator.
- **Per-task checker-function module** pattern — applies to our hidden-achievement triggers
  (we need oracle-verifiable completion anyway).

## Open questions

- Could a CrafText "Achievement" task be re-skinned with per-episode **randomized recipes**
  to force dynamics-reading? (Would convert it toward our setting.)
- Is there a framework-agnostic checker abstraction to borrow, or must we reimplement?

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[0001-build-on-crafter-not-craftax]] ·
contrast with [[rtfm-zhong-2020]], [[messenger-emma-hanjie-2021]].
