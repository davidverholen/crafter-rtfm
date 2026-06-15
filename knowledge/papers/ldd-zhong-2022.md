---
status: current
owner: crafter-rtfm
scope: shared
sources: [arxiv:2210.00066]
verified: true
read_state: read
last_reviewed: 2026-06-14
---

# LDD (Zhong et al. 2022) — Language Dynamics Distillation

> A **method**, not an env — the stronger reference baseline crafter-rtfm should ship. Its
> pretraining objective directly rewards reading-to-predict-transitions, a near-ideal fit
> for our per-episode-randomized manual. Does not (and cannot) fill our gap; it complements
> it.

## What it is

A pretrain-then-finetune method for grounded-language RL. **Phase 1:** from cheap
**unlabeled, language-annotated demonstrations** (observations only, *no action/reward
labels*), pretrain a forward-**dynamics** model that predicts the next observation; because
the language (manual/messages) lives *inside* each observation, predicting the future
forces the representation to ground language to dynamics. **Phase 2:** initialize an
actor-critic agent with those representations and add an L2 **distillation** loss to a
frozen teacher copy to prevent catastrophic forgetting. Evaluated on the five SILG envs.

## Why it matters here

Closest published *method* to our thesis, and a natural **stronger baseline** to ship
alongside no-text RL and EMMA. Its premise — reading to predict transitions — is exactly
what our randomized per-episode manual rewards.

## Gap verdict

LDD is a method, ships no benchmark (confirmed). Eval envs = NetHack, RTFM, Messenger,
ALFWorld, SymTouchdown. Among them only **RTFM** is truly read-to-learn-dynamics (low-rich
grid); Messenger partial; NetHack incidental (rules fixed/memorizable); ALFWorld + Touchdown
are instruction-following. **No env fills our gap.** Port LDD as a baseline.

## What to steal — the method, reimplementable as a crafter-rtfm baseline

- **Pretraining data**: oracle/expert rollouts whose observations embed that episode's
  manual; no action/reward labels needed. (RTFM/Messenger used 10k expert rollouts with
  actions stripped; expert > non-expert, esp. partially observable — Fig. 7.)
- **Objective** (Eq. 2): predict s_{t+1} from history s₁…s_t; loss = a differentiable
  similarity — for symbolic/grid envs, **cross-entropy over the grid of entity symbols**
  (maps cleanly onto Crafter's symbolic world map).
- **No separate text encoder** — the manual is part of the observation; that is what forces
  grounding (ablating language hurts dynamics accuracy *and* downstream RL — Sec. 4.3).
- **Architecture** (Sec. 3.3): one shared representation net f_rep feeding policy/value/
  **dynamics** heads; pretraining trains f_rep + f_δ.
- **Transfer** (Eq. 6): init the RL rep-net with pretrained weights **and** add distillation
  J_d = ‖f̃_rep(s) − f_rep(s)‖ on visited states; total J = −J_π + α_V·J_V + α_d·J_d.
  Ablations LDD-init / LDD-distill show *both* halves matter (Figs. 2–6).
- **Results**: LDD beats tabula-rasa RL, VAE pretraining, reward-shaping, and inverse-RL on
  all five SILG envs (curves, Figs. 2–11).

## Open questions

- **Venue unconfirmed from the preprint text** (project context says NeurIPS 2022 — verify
  before citing in a manuscript).
- Exact α_V, α_d and dynamics-head capacity (Appendix C/D).
- How many demo trajectories crafter-rtfm needs for a fair baseline; source from our oracle
  vs a trained no-text agent?
- Does an LDD agent's advantage **collapse under swapped/shuffled manuals** (it should, if
  its grounding is real — a free check our harness gives for the baseline itself)?

## Links

[[requirements]] · [[read-to-learn-dynamics]] · evaluated on [[silg-zhong-2021]]
([[rtfm-zhong-2020]], [[messenger-emma-hanjie-2021]]) · baseline alongside EMMA.
