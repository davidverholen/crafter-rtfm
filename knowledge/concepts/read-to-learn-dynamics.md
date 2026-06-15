---
status: current
owner: crafter-rtfm
scope: shared
sources: [arxiv:1910.08210, arxiv:2101.07393, arxiv:2505.11962]
verified: true
last_reviewed: 2026-06-14
---

# Read-to-learn-dynamics (vs instruction-following)

## What it is

Two distinct ways text can enter a grounded RL task:

- **Instruction-following**: text is a **goal** to accomplish ("place a crafting table near
  a tree"). The world's *dynamics are fixed and learnable by exploration*; text only says
  *which* outcome to pursue. Once the goal is known, the text is ignorable. (CrafText,
  ALFWorld, Touchdown.)
- **Read-to-learn-dynamics**: text is **the rules** of *this* episode (which input crafts
  which tool, which trigger fires a hidden achievement, which sprite *is* which material).
  The dynamics are **randomized per episode and not discoverable by exploration**, so the
  text carries information RL cannot otherwise obtain — reading is **mandatory**. (RTFM,
  Messenger.) **This is crafter-rtfm's target.**

## Why it matters here

crafter-rtfm's whole value is that tutorial-gated points are an *unfakeable* grounding
signal — which only holds if reading is genuinely mandatory. So the env must sit firmly on
the read-to-learn-dynamics side, and the verification harness (correct/none/swapped/
shuffled) exists to *prove* it does (a swapped manual must cost points). Confusing the two
sides is the cardinal design error — see [[requirements]] §1.

## Details — what makes reading provably mandatory (stolen from prior art)

1. **Per-episode randomization of the rules.** If the hidden rule is fixed, the agent
   memorizes it once and never reads again → pure RL. RTFM: "dynamics must differ every
   episode such that the agent cannot avoid reading by memorising a limited set of
   dynamics" ([[rtfm-zhong-2020]]).
2. **Train/eval referent disjointness.** Hold out rule/referent assignments so a memorizing
   policy provably fails at eval. Messenger: any entity→message/goal assignment used at eval
   *never* appears in training ([[messenger-emma-hanjie-2021]]). crafter-rtfm goes further —
   re-roll **every episode** (continuous swap), not only across the eval boundary.
3. **Co-occurrence neutrality.** Even with random rules, an agent can cheat via statistics
   (which words co-occur with which entity). Messenger's Single-Combination games make every
   text symbol co-occur equally with all entities, killing the shortcut. Our swapped/shuffled
   harness conditions must be co-occurrence-neutral or "no-text fails" won't be honest.
4. **Identical-observation / different-reward.** The grounding test in its purest form: two
   episodes look pixel-identical but the manual makes them reward-different, so behaviour
   *must* follow the text ([[messenger-emma-hanjie-2021]]). This is the basis of our
   `grounding = score(correct) − score(swapped)` metric.

## Open questions

- In a **rich pixel world** some dynamics ARE explorable; crafter-rtfm must design triggers
  so exploration alone can't unlock them (the grid envs sidestep this by making dynamics
  non-observable except via text). How far does that constrain mechanism design?
- Does our single per-episode manual need an explicit goal/rules split (as RTFM has) to keep
  tutorial-gated points unfakeable?

## Links

[[requirements]] · [[rtfm-zhong-2020]] · [[messenger-emma-hanjie-2021]] · [[silg-zhong-2021]]
· [[ldd-zhong-2022]] · contrast [[craftext-2025]] · gap record [[0001-verify-gap]].
