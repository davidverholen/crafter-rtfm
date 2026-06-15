---
status: current
owner: crafter-rtfm
scope: shared
sources: [arxiv:2110.10661]
verified: true
read_state: read
last_reviewed: 2026-06-14
---

# SILG (Zhong et al. NeurIPS 2021 D&B) — Multi-domain Symbolic Interactive Language Grounding

> The strongest candidate for an env that already fills our gap — and the decisive
> **gap-PASS**: SILG is *symbolic by design*, and rich-world + read-to-learn-dynamics
> **never co-occur** in any of its envs. Its authors name our exact project as future work.

## What it is

A benchmark unifying **five** grounded-language environments under one Gym interface:
**RTFM** and **Messenger** (read-to-learn-dynamics grids), **SILGNetHack** (task-spec
grid), **ALFWorld** and **SymTouchdown** (instruction-following, symbolized from ALFRED /
Touchdown). Ships a shared observation schema (world symbol grid `X(h×w×k)` + joint text
`T` + typed text fields `R` + egocentric positions `Z`) and one baseline architecture,
**SIR** (BiLSTM + FiLM² fusion + field attention), with an ablation menu (recurrent
state-tracking, entity-centric conv, entity attention, BERT).

## Why it matters here

It is the right place to *prove the gap is real* and to steal interface + eval conventions.
All five worlds are **symbolic by deliberate design**: "We focus on symbolic environments
with semantic symbols instead of raw visual observations for efficiency, interpretability,
and emphasis on abstractions over perception."

## Gap verdict — the decisive one

Assessed per constituent env:

| Env | World | Language | 
|---|---|---|
| RTFM | symbolic 6×6 | **read-to-learn-dynamics** |
| Messenger | symbolic 10×10 | **read-to-learn-dynamics** |
| SILGNetHack | symbolic grid, large/partial-obs | task-spec (≈ goal) |
| ALFWorld | symbolic object-list | **instruction-following** (goal) |
| SymTouchdown | symbolic panorama grid | **instruction-following** (goal) |

- Rich pixel/Crafter-class world? **NO for all** — symbolic by design; even ALFWorld &
  SymTouchdown are *down-converted* from rich 3D/photographic sources to symbolic grids.
- Read-to-learn-DYNAMICS? **Only RTFM & Messenger** — and those are the *symbolic-grid*
  members.
- Framework-agnostic? Envs are Gym-wrapped (✓); baselines/training are torch+TorchBeast —
  matches our env-core-stays-framework-free posture.
- **Does SILG or ANY env in it fill our gap (all three together)? NO — loudly.** The two
  target properties never co-occur: where the language is read-to-learn-dynamics the world
  is a small symbolic grid; where the world derives from something visually rich the
  language collapses to instruction-following (and is still symbolized). The authors close:
  **"We leave the challenge of developing a visually rich multi-environment grounding
  benchmark to future work."** That sentence is crafter-rtfm's mandate.

## What to steal

- **Unified Gym observation schema**: world tensor + a typed bundle of text channels — a
  clean template for our `Dict{image, manual}` (+ structured fields) observation.
- **Generalization-by-construction eval**: RTFM tests *unseen rules*; Messenger enforces
  *zero train/eval entity-role overlap* — adopt this so our "no memorization" is provable,
  not assumed. Our swapped/shuffled modes are a stricter analogue.
- **SIR baseline** (Fig. 3) as a ready manual-conditioned architecture for the P1 gate,
  with its ablation menu. Caution they report: most modeling advances are
  *environment-specific* — relevant when interpreting our own grounding scores.
- Human-gap reporting style (Table 2).

## Open questions

- Can SIR be reused as our no-text vs manual-conditioned baseline, or does a pixel world
  force a different visual encoder (likely — SIR assumes symbol-ID grids)?
- Is FiLM² text↔world fusion the right manual-conditioning for a Crafter pixel encoder, or
  do we need CNN + cross-attention?

## Links

[[requirements]] · [[read-to-learn-dynamics]] · unifies [[rtfm-zhong-2020]],
[[messenger-emma-hanjie-2021]] · evaluated-on by [[ldd-zhong-2022]] · contrast
[[craftext-2025]] · gap record [[0001-verify-gap]].
