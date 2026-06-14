---
status: current
owner: human
scope: local
sources: [arxiv:2101.07393]
verified: true
last_reviewed: 2026-06-14
---

# 0003: Grounding (swapped) is a first-class metric; the unstaged task is the rich-world headline

**Status:** accepted (per the consumer/world-model maintainer's steer, 2026-06-14)

## Context

The env-staging gate design ([[0003-r0-world-conditioned-staged-gate]]) is sound and stays:
it isolates manual-access as the only variable, which is exactly right for a CI assertion. But
two framing risks could quietly hollow out the benchmark's claims:

1. **The swapped-manual result is what rules out a confound.** "no-text scores 0" alone is
   ambiguous — maybe the agent just *can't perform the gesture*. The swapped result (a wrong
   manual *costs* points) is what proves behaviour follows the manual's *content*. It is the
   credibility-critical number (Messenger's referent-swap, [[messenger-emma-hanjie-2021]]).
   Caveat: swap only truly bites on a *learner* — a scripted reader trivially follows a swapped
   manual, so today's swapped=0.00 just confirms the script reads literally. The gold-standard
   referent-swap test pairs with the learned stub ([[0002-baselines-are-an-optional-torch-isolated-extra]]).
2. **Staging is the gate mechanism, not the benchmark task.** The staged gate proves *reading
   is mandatory*. The **rich-world** claim must stay anchored to the **unstaged**
   navigate-to-condition task (the agent reaches the world condition itself), or "rich-world"
   silently collapses into "perform a gesture when handed the precondition."

## Decision

- Report **grounding = score(correct) − score(swapped)** as a **first-class metric alongside
  reading-necessity**, everywhere results are surfaced (harness output, README, leaderboard).
- The **unstaged** navigate-to-condition task is the **headline scientific goal**; env-staging
  is documented as a *gate-only* device. The "rich-world" claim is anchored to the unstaged
  task, demonstrated by a learner (not the scripted oracle).

## Consequences

- The harness/README lead with both reading-necessity *and* grounding.
- Rich-world solvability is an explicit, still-open deliverable (the learned stub / consumer),
  not something the staged gate is allowed to claim.
- R2 referent-swap is sequenced *with* the learned stub, not before it.

## Links

[[requirements]] · [[0002-baselines-are-an-optional-torch-isolated-extra]] ·
[[0003-r0-world-conditioned-staged-gate]] · [[messenger-emma-hanjie-2021]] ·
[[read-to-learn-dynamics]]
