# Knowledge Base Index

One line per page. Updated on every ingest. Conventions: `_schema/SCHEMA.md`,
process: `_schema/PROCESS.md`, raw sources: `sources/SOURCES.md`, backlog: `sources/QUEUE.md`.

## Design & strategy

This project's own synthesis — the requirements/spec and build strategy (distinct from
the field-knowledge concepts; ADRs in Decisions record the frozen calls these elaborate).

- [requirements](design/requirements.md) — THE SPEC: read-to-learn-dynamics grounding benchmark on Crafter; mandatory-reading mechanisms (R1/R2/R3), manual generation, verification harness, baselines, phased build with the P1 gate (draft, source of truth)
- [env-architecture](design/env-architecture.md) — the `crafter_rtfm` package structure + the load-bearing invariants P1+ must respect: the info-vs-obs leakage boundary, single-entropy-source determinism, gym contract, harness/mechanism extension points (draft, P0 implemented)
- [roadmap](design/roadmap.md) — strategic sequencing (consumer/world-model steer): env is validated; consumer not ready yet → build to scientifically-complete + self-validated, then pause. Priority: R1 → quarantined learnable stub → pause (current)
- [rung4-env-api](design/rung4-env-api.md) — the env-API surface the world-model rung-4 consumer needs (handoff HO-0005): raw manual in obs, privileged rule in info, four-mode harness, content-disjoint held-out splits (`splits.py`), no-text-fails gate pointers (R0World/R1; R2 not built), seed reproducibility (current)

## Concepts

Field knowledge — techniques and phenomena that hold independent of this project.

- [read-to-learn-dynamics](concepts/read-to-learn-dynamics.md) — text = the *rules* of this
  episode (our target) vs instruction-following (text = a goal); what makes reading provably
  mandatory: per-episode randomization, train/eval referent disjointness, co-occurrence
  neutrality, identical-obs/different-reward (current)

## Papers

Prior art ingested in the verify-gap-first pass (2026-06-14). Each carries a three-axis gap
verdict + what-to-steal.

- [craftext-2025](papers/craftext-2025.md) — instruction-following on Craftax (JAX); closest
  by world, wrong task type + framework-locked → doesn't fill gap (current)
- [rtfm-zhong-2020](papers/rtfm-zhong-2020.md) — the read-to-learn-dynamics namesake; tiny
  symbolic grid → doesn't fill gap; steal randomization protocol + txt2π/FiLM² (current)
- [messenger-emma-hanjie-2021](papers/messenger-emma-hanjie-2021.md) — referent-swap (our R2)
  + EMMA entity↔text attention baseline; tiny grid → doesn't fill gap (current)
- [silg-zhong-2021](papers/silg-zhong-2021.md) — multi-env grounding benchmark, symbolic by
  design; the decisive gap-PASS; steal unified interface + eval conventions (current)
- [ldd-zhong-2022](papers/ldd-zhong-2022.md) — Language Dynamics Distillation; a *method* to
  ship as a stronger baseline (pretrain language-conditioned dynamics → distill into RL) (current)

## Decisions (ADRs)

- [0001-build-on-crafter-not-craftax](decisions/0001-build-on-crafter-not-craftax.md) — original Crafter (PyTorch/gym, framework-agnostic) over Craftax/JAX (proposed)
- [0002-baselines-are-an-optional-torch-isolated-extra](decisions/0002-baselines-are-an-optional-torch-isolated-extra.md) — learned baselines live behind `[baselines]`, torch never in core/core-CI; serious learned eval is the consumer's (accepted)
- [0003-grounding-metric-and-unstaged-task-are-first-class](decisions/0003-grounding-metric-and-unstaged-task-are-first-class.md) — report grounding (swapped) first-class; the unstaged navigate-to-condition task is the rich-world headline, staging is gate-only (accepted)
- [0004-stub-acceptance-is-swap-following-on-a-learner](decisions/0004-stub-acceptance-is-swap-following-on-a-learner.md) — the learnable stub's binding acceptance is swap-following ON A LEARNER, not gate-clearing; the swapped control is mandatory (accepted)

## Experiments

- [0001-verify-gap](experiments/0001-verify-gap.md) — verify-gap-first gate: no existing env
  fills rich-world + read-to-learn-dynamics + framework-agnostic → **gate PASSES, build
  proceeds** (draft, awaiting human review)
- [0002-p1-r0-mandatory-reading-gate](experiments/0002-p1-r0-mandatory-reading-gate.md) — the
  critical P1 gate: R0 ritual achievements → no-text/none/swapped score 0.00, oracle/reader
  score 1.00, reading-necessity = grounding = 1.00 → **gate PASSES** (pre-registered; CI-wired)
- [0003-r0-world-conditioned-staged-gate](experiments/0003-r0-world-conditioned-staged-gate.md)
  — rich-world enrichment: world-conditioned triggers + env-staged confound-free gate →
  same perfect separation; floor rests on gesture entropy → **gate PASSES** (pre-registered; CI-wired)
- [0004-r1-randomized-recipes-staged-gate](experiments/0004-r1-randomized-recipes-staged-gate.md)
  — R1, the canonical read-to-learn-dynamics mechanism (scrambled recipes); staged gate, L=3
  for a robust floor → **gate PASSES** (pre-registered; CI-wired)
- [0005-learnable-stub-swap-following](experiments/0005-learnable-stub-swap-following.md) — the
  learnable stub: a LEARNER reads held-out recipes and **follows the swapped manual**
  (correct/grounding/swap-follow = 1.00) → grounding is non-vacuous → **gate PASSES**; the env
  is self-validated (pre-registered; torch-isolated, skipped in core CI)
- [0006-vision-reading-necessity-one-shot](experiments/0006-vision-reading-necessity-one-shot.md)
  — HO-0006: an adaptive no-text agent brute-forces a short staged trigger from the within-episode
  reward (search leak, 0.70); `one_shot` scoring closes it (→0.00) while reading still solves +
  follows swaps → **gate PASSES**; recommended config for vision/RL consumers (pre-registered; CI-wired)
- [0007-reading-shaping-ignition](experiments/0007-reading-shaping-ignition.md) — HO-0007:
  `one_shot` was too sparse to ignite a from-scratch learner; `reading_shaping_coef` gives a dense
  reading-gated gradient (reader 20× a cycler; search-proof; annealable/off at eval) → **properties
  PASS** (ignition itself is world-model's to confirm) (pre-registered; CI-wired)

## Wanted pages (linked but not yet written)

- (none open — prior-art paper pages now written; new wants get added here as `[[links]]`
  are introduced)
