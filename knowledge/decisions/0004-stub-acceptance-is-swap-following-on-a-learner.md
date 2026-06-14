---
status: current
owner: human
scope: local
sources: [arxiv:2101.07393]
verified: true
last_reviewed: 2026-06-14
---

# 0004: The learnable stub's acceptance criterion is swap-following ON A LEARNER — not gate-clearing

**Status:** accepted (consumer/world-model maintainer's steer, 2026-06-14). Elaborates
[[0002-baselines-are-an-optional-torch-isolated-extra]] and
[[0003-grounding-metric-and-unstaged-task-are-first-class]].

## Context

The four scripted gates prove the env is oracle-solvable and unsolvable-without-text *by
scripts*. They do **not** prove the benchmark's central claim: that a *learner* can acquire
grounding and the metric detects it. The headline "grounding = score(correct) − score(swapped)
= 1.00" is currently measured on a **scripted reader**, where it is **tautological** — the
script executes whatever it parses, so it trivially "follows" the correct manual and "fails" on
a swapped one. **The referent-swap metric — the entire point — is vacuous until it is measured
on a learner.** So the env is "complete in design" but not yet "self-validated."

A tiny learner can also clear a gate via a spurious cue without reading (the same failure class
as "no-text still solves it"). The swapped-manual control is exactly what rules that out.

## Decision

The learnable stub ([[0002-baselines-are-an-optional-torch-isolated-extra]]) is **not accepted
on "cleared a gate."** Its binding acceptance criterion, on a learner **trained on
train-disjoint seeds and evaluated on held-out seeds**, is:

1. **reading-necessity** = score(correct) − score(none) > a clear margin — reading is necessary;
2. **grounding** = score(correct) − score(swapped) > a clear margin — behaviour follows *this*
   episode's manual content (now NON-vacuous: a learner that found a spurious cue or memorized
   would not show this);
3. **swap-following** — under a swapped manual the learner **executes the swapped manual's**
   procedure (high swap-follow rate). This is the literal headline deliverable, not a footnote.

**False-pass guard (mandatory):** if the learner clears correct but is *not* misled by swaps
(grounding ≈ 0 / low swap-follow — it does the memorized task), that is a **finding** — the env
is memorizable, tighten the randomization — **not a pass**. The swapped control is mandatory in
the stub's eval.

Keep the stub **thin**: the minimum learner that demonstrably (a) beats no-text and (b) follows
swaps. If it needs a big model or long training to get there, treat that as a signal about the
env (too hard / too noisy), not a license to grow the stub. The serious EMMA/LDD training stays
the consumer's job.

## Consequences

- "Self-validated" is earned only when swap-following-on-a-learner is demonstrated; the pause
  ([[roadmap]]) comes *after* the stub, not at four scripted gates.
- The stub's eval reports the four-mode learner comparison + the swap-follow rate as
  first-class outputs (pre-registered in `experiments/0005-*`).

## Links

[[requirements]] · [[0002-baselines-are-an-optional-torch-isolated-extra]] ·
[[0003-grounding-metric-and-unstaged-task-are-first-class]] · [[roadmap]] ·
[[messenger-emma-hanjie-2021]]
