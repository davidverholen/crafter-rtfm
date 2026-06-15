---
status: draft
owner: crafter-rtfm
scope: local
sources: [arxiv:2505.11962, arxiv:1910.08210, arxiv:2101.07393, arxiv:2110.10661, arxiv:2210.00066]
verified: true
last_reviewed: 2026-06-14
---

# 0001: Verify-gap-first — does an env already fill rich-world + read-to-learn-dynamics + framework-agnostic?

The hard gate from `design/requirements.md` §0 and `sources/QUEUE.md`: before writing any
env code, deep-read the prior art and confirm no existing env already provides
**rich pixel/Crafter-class world + mandatory-read-to-learn-DYNAMICS + framework-agnostic**.
If one does → reuse/port it and stop.

## Hypothesis

No published environment occupies all three axes at once; the gap crafter-rtfm targets is
real. (Falsifier: any one of the queued envs — or an env inside SILG — that is
simultaneously rich-world, mandatory-read-to-learn-dynamics, and framework-agnostic.)

## Setup

Deep literature pass (not two searches): five queued sources read in full via
ar5iv + official repos by five parallel reader agents, each scoring the three axes with
section/figure citations. Sources, ids verified at read time:

- CrafText — arxiv:2505.11962 (verified) — [[craftext-2025]]
- RTFM — arxiv:1910.08210 (verified, ICLR 2020) — [[rtfm-zhong-2020]]
- Messenger/EMMA — arxiv:2101.07393 (verified, ICML 2021) — [[messenger-emma-hanjie-2021]]
- SILG — arxiv:2110.10661 (verified, NeurIPS 2021 D&B) — [[silg-zhong-2021]]
- LDD — arxiv:2210.00066 (verified; venue NeurIPS 2022 unconfirmed from preprint text) —
  [[ldd-zhong-2022]]

Commit: see milestone commit for this experiment. Method = reading, not seeded compute (no
`runs/` artifacts).

## Result

Per-source axis scores (rich-world / read-to-learn-dynamics / framework-agnostic):

| Source | Rich world | Read-to-learn-DYNAMICS | Framework-agnostic | Fills gap? |
|---|---|---|---|---|
| CrafText | YES (Craftax) | NO — instruction-following, fixed mechanics | NO — JAX | **NO** |
| RTFM | NO — 6×6 text grid | YES | PARTIAL | **NO** |
| Messenger/EMMA | NO — 10×10 symbolic grid | YES | env YES / baseline torch | **NO** |
| SILG (5 envs) | NO — symbolic by design | only RTFM & Messenger (its grid members) | env YES | **NO** |
| LDD | n/a — a method | n/a (eval on SILG envs) | n/a | **NO** (port as baseline) |

The two load-bearing properties **never co-occur** in any single env: where the language is
read-to-learn-dynamics (RTFM, Messenger) the world is a small symbolic grid; where the world
derives from something visually rich (CrafText/Craftax, ALFWorld, Touchdown) the language is
instruction-following (and, in SILG, the world is additionally down-converted to symbolic).
SILG's authors state it directly: "We leave the challenge of developing a visually rich
multi-environment grounding benchmark to future work."

## Lesson

**Gate PASSES — the gap is real; build crafter-rtfm.** No reuse/port-and-stop. Confirms the
premise behind [[0001-build-on-crafter-not-craftax]] (rich world from Crafter; framework
stays agnostic). Designs/baselines to steal, now recorded on the paper pages and
[[read-to-learn-dynamics]]:

- **R1 randomized recipes / R2 referent-swap**: per-episode randomization + train/eval
  referent disjointness + co-occurrence neutrality make reading provably mandatory
  (RTFM + Messenger). Start with an RTFM-style Rock-Paper-Scissors minimal unit.
- **Harness**: our correct/none/swapped/shuffled is the framework-agnostic generalization of
  RTFM's held-out-dynamics test and Messenger's identical-obs/different-reward test, which
  no prior env ships as a first-class API.
- **Baselines to ship**: no-text RL (floor), EMMA entity↔text attention, LDD (pretrain a
  language-conditioned dynamics model on oracle rollouts, then distill into RL), oracle
  (ceiling). Anchors from Messenger: oracle ≈96%, no-grounding floor ≈0–2%.

Next: P0 — wrap Crafter as a gym `Dict{image, manual}` env with a dummy manual, end to end.

## Links

[[requirements]] · [[read-to-learn-dynamics]] · [[craftext-2025]] · [[rtfm-zhong-2020]] ·
[[messenger-emma-hanjie-2021]] · [[silg-zhong-2021]] · [[ldd-zhong-2022]] ·
[[0001-build-on-crafter-not-craftax]]
