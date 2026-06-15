---
status: current
owner: crafter-rtfm
scope: shared
sources: [arxiv:2101.07393]
verified: true
read_state: read
last_reviewed: 2026-06-14
---

# Messenger / EMMA (Hanjie et al. ICML 2021) — Grounding Language to Entities and Dynamics

> Source of our **R2 referent-swap** (gold-standard grounding test) and the **EMMA**
> entity↔text attention baseline. Read-to-learn-dynamics ✓, env framework-agnostic ✓ —
> but a tiny symbolic grid. Does **not** fill our gap (fails world-richness).

## What it is

A multi-task **10×10 symbolic grid** RL benchmark (5 actions; observations are entity IDs
in cells, **not pixels**). Each game ships a free-form **manual describing the dynamics** —
which entity is enemy/message/goal and how it moves (chasing/fleeing/immovable). The
objective is *fixed* ("fetch the message, deliver to the goal, avoid enemies"); only the
entity→role assignment changes per game and is stated **only in the manual**. 12 entities;
3 difficulty stages (S1 immovable, S2 mobile, S3 +distractor). 5,316 crowdsourced
descriptions. Gym env (`gym.make('msgr-train-v2')`); EMMA model needs PyTorch+BERT. Code:
github ahjwang/messenger-emma.

## Why it matters here

Closest prior art on *our* axis: text = the *rules of this game*, not a goal. The
decoupling is explicit — "two games may have identical observations but differ in the
reward function" — so reward-from-pixels is underdetermined and reading is mandatory.
Validated end-to-end: text-conditioned EMMA ~85% vs no-grounding txt2π ~0–2.5% — exactly
the P1-gate shape (oracle SOLVES, no-text FAILS).

## Gap verdict

- Rich pixel/Crafter-class world? **NO** — tiny symbolic 10×10 grid, no crafting/resource
  tree (Sec. 4).
- Mandatory read-to-learn-DYNAMICS? **YES** — identical obs, different reward; roles held
  out across train/eval so they can't be memorized (Sec. 4).
- Framework-agnostic? **PARTIAL** — env is plain Gym/Py-VGDL (no DL deps); EMMA baseline
  needs PyTorch+BERT.
- **Fills our gap? NO** — fails world-richness. crafter-rtfm = the rich-world version of
  this idea. Port the protocol, not the world.

## What to steal

1. **Referent-swap split** (our R2 mechanism): of P(12,3)=1,320 entity-role combos, use
   44 train / 32 val / 32 test, with the hard constraint that *any* entity→message/goal
   assignment in eval **never** appears in training (Sec. 4). We extend it: re-roll the
   assignment **every episode** so the swap is continuous, not just at the eval boundary.
2. **Single-Combination games + sub-worlds** to neutralize *co-occurrence* shortcuts: make
   every text symbol co-occur equally with all entity symbols, so statistics are
   uninformative and grounding must come from reading (Sec. 4, Fig. 2). → our
   shuffled/swapped harness conditions must be co-occurrence-neutral too, or a no-text
   baseline could exploit statistics instead of truly failing.
3. **Held-out descriptions/synonyms** (2,863/1,227/1,226) for lexical-vs-semantic grounding
   (EMMA 75% vs BAM 8.5% on unseen synonyms, Table 4) → held-out surface forms for our
   templated manual.
4. **EMMA architecture** (Eqs. 1–4) as our manual-conditioned baseline: frozen-BERT
   per-description key/value via learned pooling (u_k,u_v); **entity-symbol query** →
   scaled dot-product attention over descriptions → x_e written back at the entity's grid
   coords; 3-frame stack → conv → FFN → action.
5. **Metric + baselines**: win rate; **O-Map oracle 96%** (upper bound that must SOLVE);
   txt2π/Mean-BOS ~0–2% (no-grounding floor) → our gate's oracle/no-text anchors.

## Open questions

- Messenger swaps roles only across the train/eval boundary; we want per-episode re-roll —
  does the EMMA attention baseline still learn to read under continuous swap?
- Co-occurrence control gets expensive with a rich crafting tree (many entities/recipes) —
  how to keep manual symbols co-occurrence-neutral at Crafter scale?
- Entity-query attention assumes symbol IDs; does it transfer to pixel obs, or do we need
  an object/slot front-end first?

## Links

[[requirements]] · [[read-to-learn-dynamics]] · sibling grid env [[rtfm-zhong-2020]] ·
unified in [[silg-zhong-2021]] · method [[ldd-zhong-2022]] · contrast [[craftext-2025]].
