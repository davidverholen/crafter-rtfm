---
status: draft
owner: crafter-rtfm
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# 0006: Reading-necessity for an adaptive/vision learner — the within-episode search leak + one-shot fix

Handoff HO-0006@commons: world-model's vision+text rung-4 agent solves r1 (length-1) *without
reading* — `swapped ≈ correct`, `swap_follow ≈ 0`. Their diagnosis: env-staging leaks the recipe
visually. This experiment locates the leak precisely and fixes it.

## Diagnosis (refines the handoff)

The dominant leak is **within-episode SEARCH**, not static vision:

- An **adaptive no-text** agent that cycles craft actions (`harness.SearchPolicy`) scores **0.70**
  on staged R1 **length-1** with `manual=NONE` — it brute-forces the gesture from the within-
  episode reward (staged precondition persists + unlimited attempts + 10-action gesture space).
  The scripted `NoTextPolicy` (non-adaptive) scored ~0, so the prior gate **missed this**.
- At **length-3** the same search scores **0.00** (10³ sequences aren't searchable in the budget) —
  the existing R1/R0World gates were robust; world-model dropped to length-1 (because length-3 was
  unlearnable-by-reading for their agent), and length-1 is searchable.
- **Static** vision is a minor leak: the gesture is only **0.143**-predictable from the staged
  inputs (chance 0.10) — i.e. the gesture is ~independent of the observable staged state. So the
  fix must close *search*, not merely hide a visual correlate.

## Hypothesis / fix

**`one_shot` scoring**: the tutorial opportunity is forfeit after the first gesture-length window
of actions — the agent gets ONE attempt. This removes the search shortcut, so reading is the only
way to act correctly first try. Pre-registered gate (`tests/test_r1_vision_safe.py`), staged R1:

- **Leak reproduced**: without `one_shot`, `SearchPolicy(none)` ≥ 0.5 at length-1.
- **Fixed**: with `one_shot`, length-2: `SearchPolicy(none)` ≤ 0.05 AND `NoTextPolicy(none)` ≤ 0.05.
- **Reading still solves**: `oracle(correct)` ≥ 0.95, `reader(correct)` ≥ 0.95, `swap_follow` ≥ 0.80.
- **Not statically visually inferable**: best P(gesture | staged inputs) ≤ 0.25 (~chance).

## Result

| condition | search(none) | notext(none) | oracle | reader(correct) | swap_follow |
|---|---|---|---|---|---|
| L=1 staged, one_shot OFF (the leak) | **0.70** | 0.80 | 1.00 | 1.00 | 1.00 |
| L=1 staged, one_shot ON | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| L=2 staged, one_shot ON | **0.00** | 0.00 | 1.00 | 1.00 | 1.00 |

Static gesture-from-inputs predictability: **0.143** (chance 0.10). **GATE PASSES** — one_shot
closes the search leak; reading remains necessary and sufficient; the gesture is not visually
inferable.

## Lesson

The reading-necessity guarantee had a blind spot: the gate only tested a **non-adaptive** scripted
no-text policy, so it missed that an **adaptive** agent (vision+text RL with belief-updating) can
brute-force a short trigger from the within-episode reward on a staged env. The fix is `one_shot`
(one attempt → search is useless → reading is mandatory). Generalizable lesson: a staged
controlled-A/B gate must test an **adaptive** no-text baseline, not just a fixed one — staging that
hands the precondition + unlimited attempts is search-exploitable for short triggers.

`one_shot` is the recommended config for **vision/adaptive (RL) consumers**; the existing
length-3 gates already resist search for non-staged/long-gesture use. world-model re-runs its
agent under `one_shot` to confirm the gate now bites for vision+text.

## Links

[[requirements]] · [[env-architecture]] · [[rung4-env-api]] · [[0004-r1-randomized-recipes-staged-gate]]
· [[0005-learnable-stub-swap-following]]
