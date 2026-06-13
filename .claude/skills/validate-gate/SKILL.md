---
name: validate-gate
description: >
  Run crafter-rtfm's own validation gate — the proof that reading is mandatory: a no-text
  RL agent must FAIL and the oracle must SOLVE (and a manual-conditioned agent must beat
  no-text). Use to clear the P1 gate (R1 recipes) and every later phase gate. Refuses to
  report PASS if a no-text agent still solves the task.
---

# Validate the mandatory-reading gate

The benchmark's reason to exist is that tutorial-gated points are unfakeable. This skill
runs the ablation that proves it, for the mechanism under test (P1 = R1 randomized
recipes; later P2/R2 referent-swap, P3/R3 hidden dynamics). Authoritative spec:
`knowledge/design/requirements.md` §3.5 (harness) + §7 (gates). This is a specialised
`/run-experiment` — follow that skill's pre-register/record/route discipline too.

## The gate — all three must hold, on held-out eval seeds

1. **no-text RL FAILS** — score(`none`) ≈ chance / floor. If a no-text agent solves it,
   the env design is broken: the rules are obtainable without reading. **STOP and fix the
   env — do not pass the gate.** This is the cardinal failure (requirements §7).
2. **oracle SOLVES** — score(oracle, structured rules exposed directly) ≈ ceiling. Proves
   the task is solvable *with* the information, so the no-text failure is about *reading*,
   not an impossible task.
3. **reading helps** — score(`correct`) > score(`none`) by a clear, pre-registered
   margin; ideally score(`swapped`) ≤ score(`none`) (a wrong manual actively misleads ->
   proof the agent reads, not just benefits from text being present).

## Procedure

1. **Pre-register** — an experiment page `knowledge/experiments/NNNN-<gate>.md` with the
   hypothesis first (e.g. "under R1, score(none) ≈ chance and score(oracle) ≈ ceiling over
   N eval seeds"), the *exact* numeric thresholds that count as pass/fail, the seeds, and
   the command line. Register thresholds up front so the gate can't be rationalised after
   the fact.
2. **Run** the harness across modes (`none / correct / swapped / oracle`) on the
   registered eval seeds (disjoint from training seeds). Record command line, seeds, and
   `git rev-parse --short HEAD`.
3. **Record** numbers into the experiment page exactly as observed (Result = facts, no
   interpretation, never retro-edited).
4. **Decide** — PASS only if all three conditions hold. If no-text solves -> report FAIL:
   the env design failed; the next action is fixing the env, not the report.
5. **Wire it in** — the gate must also exist as a fast `tests/` assertion (a cheap proxy
   config that still separates no-text from oracle) so CI guards it (requirements §9).
6. **Route** — the experiment page is the durable record; update affected pages; propose
   an ADR if a design choice fell out. Conclude at a `/milestone`.

Never weaken the gate's assertion to make it pass. A gate that goes green when it
shouldn't is worse than no gate.
