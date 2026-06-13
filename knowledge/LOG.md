# Knowledge Base Log

Append-only. Entry format: `## [YYYY-MM-DD] <ingest|query|lint|curation> | <title>`

## [2026-06-14] curation | repo bootstrapped

Scaffold + requirements + knowledge base for **crafter-rtfm** created. The
context-architecture KB was re-instantiated from the world-model sibling project
(Karpathy LLM Wiki structure × Context Architecture operating model): `_schema/`
(SCHEMA + PROCESS + 3 templates), `INDEX`, this `LOG`, `sources/QUEUE`, `decisions/`,
`design/`, and empty `concepts/` + `experiments/` placeholders.

Requirements seeded from the authoring world-model project's grounding-env spec into
`design/requirements.md` (the canonical source of truth): a read-to-learn-dynamics
grounding benchmark on Crafter — mandatory-reading mechanisms (R1 randomized recipes /
R2 referent-swap / R3 hidden dynamics), faithful manual generation, the verification
harness (correct/none/swapped/shuffled + reading-necessity & grounding metrics, the
differentiator), the gym `Dict{image,manual}` interface, baselines (no-text RL, EMMA,
LDD, oracle), and the phased build with the **P1 validation gate** (no-text RL must fail,
oracle must solve).

Seed ADR 0001 (proposed): build on the original Crafter (PyTorch/gym, framework-agnostic)
over Craftax/JAX, since CrafText is JAX and the env core must stay DL-framework-free.

Prior art queued (verify-gap-first gate, before any env code): CrafText, RTFM,
Messenger/EMMA, SILG, Language Dynamics Distillation. Key distinction recorded in the
QUEUE: instruction-following (text = goal) vs reading-to-learn-dynamics (text = rules,
OUR target). Env not yet implemented — this is SPEC/scaffold stage.

## [2026-06-14] curation | goal sharpened (tutorial-gated hidden achievements) + license corrected

The maintainer reiterated the core goal: extend Crafter with ADDITIONAL achievements that are
hidden from pure exploration but unlockable ONLY by reading a per-episode tutorial -> tutorial
points are a direct, unfakeable grounding signal. Added as the HEADLINE mechanism R0 in
requirements.md (with the critical per-episode-randomization rule: triggers must vary each
episode or the agent memorizes once and stops reading); led the Purpose, README, and CLAUDE
mission with it. LICENSE corrected to a legally-clean dual-copyright MIT: retains Crafter (c)
2021 Danijar Hafner (MIT requires it for derivatives) + adds (c) 2026 David Verholen for
crafter-rtfm. Crafter verified MIT from the installed package.
