---
status: draft
owner: crafter-rtfm
scope: local
sources: [arxiv:2101.07393]
verified: false
last_reviewed: 2026-06-14
---

# 0005: The learnable stub — does a LEARNER follow the swapped manual?

The validation that makes the grounding metric non-vacuous (ADR
[[0004-stub-acceptance-is-swap-following-on-a-learner]]). A thin, torch-isolated, text-only
learner is trained to read the manual and act, then evaluated across all four harness modes on
**held-out** seeds — the swapped control is mandatory.

## Hypothesis

A thin text-conditioned policy, trained by behaviour-cloning the oracle's actions **from the
manual text only** (never the structured facts) on train seeds, and evaluated on disjoint
held-out seeds of the staged R1 recipe gate:

1. score(correct) ≫ score(none) — reading is necessary, learned (not scripted);
2. grounding = score(correct) − score(swapped) > 0 — follows *this* manual's content (NON-vacuous
   on a learner that could have memorized or found a cue);
3. swap-follow rate high — under a swapped manual it performs the **swapped** manual's procedure.

Falsifier (a finding, not a pass): correct high but grounding ≈ 0 / swap-follow low → the
learner memorized / found a spurious cue → the env is memorizable; tighten randomization.

## Setup

`crafter-rtfm[baselines]` (torch, quarantined from core + core CI). Learner: a small pointer
attention over manual tokens, step-conditioned, output = action; trained by BC on oracle
(manual, step → action) pairs from N_train train seeds (text only, facts withheld). Eval: the
learner is a harness `Policy`; run it in correct/none/swapped on N_eval held-out seeds (disjoint
from train). swap-follow rate = fraction of swapped episodes where the learner's actions equal
the **displayed** (swapped) manual's procedure (`info["displayed_facts"]`). Target gate: staged
R1 recipe (K=1, L=3). Seeds, command line, and `git rev-parse --short HEAD` recorded at run.

Pre-registered pass thresholds (mean over held-out seeds; looser than the scripted gates — this
is a learner):

- score(correct) ≥ 0.80
- score(none) ≤ 0.20
- grounding = correct − swapped ≥ 0.50
- swap-follow rate ≥ 0.80

PASS = all four hold. Test: `tests/test_baselines.py::test_learner_follows_swapped_manual`
(skipped when torch is absent — never in core CI).

## Result

Trained `crafter_rtfm.baselines.train_reader(seeds=1000..1255, length=3, epochs=400, seed=0)`
(pointer attention, dim=32, ~5s CPU), evaluated on held-out disjoint seeds 100..119 of the
staged R1 recipe gate. CI assertion `tests/test_baselines.py::test_learner_follows_swapped_manual`
(skipped without torch). Means over held-out seeds:

| measurement | value | threshold | pass |
|---|---|---|---|
| score(correct) — learner reads | **1.00** | ≥ 0.80 | ✅ |
| score(none) | **0.00** | ≤ 0.20 | ✅ |
| score(swapped) | **0.00** | — | — |
| grounding = correct − swapped | **1.00** | ≥ 0.50 | ✅ |
| swap-follow rate | **1.00** | ≥ 0.80 | ✅ |

**GATE PASSES — grounding now bites on a LEARNER, not a script.** Independent review verified
the result is earned, not leaked/trivial: (1) train (1000–1255) and eval (100–119) seeds are
disjoint *ranges*, so their recipes differ (correction: both env and training draw the rule from
`default_rng([seed,1])` — disjointness is by range, not a salt; the rigorous content-disjoint
split now lives in `splits.py`, HO-0005); (2) the learner reads TEXT only (facts as BC targets); (3)
with `epochs=0` the architectural prior alone scores correct=0.15 — so the reading rule is
genuinely *learned*, not hardcoded by the ordinal/copy features; (4) traced held-out seed 105:
under a swapped manual the learner emits the **swapped** procedure, not the true one — literal
swap-following; (5) stable across runs and three other eval slices.

## Lesson

The benchmark is now **self-validated**: a learner acquires grounding from the manual and the
swapped-manual metric detects it. This closes the gap ADR 0004 identified — the scripted
`grounding=1.00` was tautological; the learned `grounding=1.00` + `swap-follow=1.00` is not (a
memorizer or spurious-cue learner would fail both, since eval recipes are unseen and the trigger
is unobservable). The four-mode harness + env-staging carried over to a learner with no change.
The env is **not** memorizable at this config — had the learner ignored swaps, that would have
been a finding to tighten randomization; it did not.

Per [[roadmap]], the build pauses here (scientifically complete + self-validated). The serious
EMMA/LDD learned evaluation, R2 referent-swap on a learner, and breadth/packaging await the
consumer (world-model) surfacing concrete needs.

## Links

[[requirements]] · [[0004-stub-acceptance-is-swap-following-on-a-learner]] ·
[[0002-baselines-are-an-optional-torch-isolated-extra]] · [[read-to-learn-dynamics]] ·
[[0004-r1-randomized-recipes-staged-gate]] · [[messenger-emma-hanjie-2021]]
