---
status: current
owner: human
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# 0002: Learned baselines are an optional, torch-isolated extra — never in the core

**Status:** accepted (per the consumer/world-model maintainer's steer, 2026-06-14)

## Context

The mandatory-reading gates ([[0002-p1-r0-mandatory-reading-gate]],
[[0003-r0-world-conditioned-staged-gate]]) are proven by *scripted* oracle/reader/no-text
policies. A benchmark that only a privileged scripted oracle solves, with no learner shown,
reads as "maybe impossible" — the RTFM/Messenger/SILG lineage all ship a learned EMMA-style
baseline for credibility ([[rtfm-zhong-2020]], [[messenger-emma-hanjie-2021]],
[[silg-zhong-2021]], [[ldd-zhong-2022]]). But the env core must stay framework-agnostic
(ADR [[0001-build-on-crafter-not-craftax]], requirements §2/§3.4), and the *serious* learned
evaluation (a real EMMA/LDD training run proving rich-world solvability) is the **consumer's**
job downstream, not the benchmark's.

## Decision

- The env core, harness, scripted baselines, and core CI stay **free of torch/jax** (ADR 0001
  holds).
- Any learned baseline lives behind an **optional extra**: `pip install crafter-rtfm[baselines]`,
  with torch isolated in a separate subpackage and excluded from core CI.
- The benchmark ships only a **thin learnable reference stub** (enough to show a learner can
  clear the gate). The heavy EMMA/LDD-style training run that proves rich-world solvability is
  done by the consumer (world-model), which brings its own learning stack.

## Consequences

- The benchmark stays reusable by any framework; consumer-compute posture stays clean.
- "Is the task learnable?" is answered by a quarantined stub, not by coupling the env to a DL
  framework.
- Referent-swap as a *grounding* test only truly bites on a learner (a scripted reader
  trivially "follows" a swapped manual), so the gold-standard R2 evaluation is inseparable
  from the learned stub — see [[0003-grounding-metric-and-unstaged-task-are-first-class]].

## Links

[[requirements]] · [[0001-build-on-crafter-not-craftax]] ·
[[0003-grounding-metric-and-unstaged-task-are-first-class]] · [[ldd-zhong-2022]]
