# crafter-rtfm

A standalone, pip-installable **benchmark environment**: a *read-the-manual-to-learn-the-dynamics*
grounding benchmark built on the original [Crafter](https://github.com/danijar/crafter).

**The goal in one sentence:** extend Crafter with **additional achievements that are hidden from
pure exploration but unlockable only by reading a per-episode tutorial** — so the points earned
from those tutorial-gated achievements directly, unfakeably measure whether the agent grounded
the text. The hidden triggers are *randomized every episode* (so the agent must keep reading, not
memorize), in a rich, pixel-based, Crafter-class world.

This is **not** instruction-following (where text is a *goal*, e.g. CrafText). Here
**text is the rules** — the manual carries information the agent cannot obtain by
exploration alone, but can easily act on once read.

> **Status: SPEC / scaffold stage — the environment is not yet built.**
> This repository currently contains the requirements, the knowledge base, and packaging
> scaffold. See [`knowledge/design/requirements.md`](knowledge/design/requirements.md)
> for the full spec and [`knowledge/INDEX.md`](knowledge/INDEX.md) to navigate.

## Headline feature: the grounding-verification harness

The differentiator is a first-class **verification harness** that proves whether an
agent's grounding is *real* rather than spurious "text-presence correlates with success."
It ships eval modes selectable per episode:

- `correct` — the true manual for this episode
- `none` — no manual
- `swapped` — a correct-format manual from a *different* episode (wrong facts)
- `shuffled` — this episode's manual with its facts permuted (wrong mapping)

and reports two metrics:

- **reading-necessity** = score(`correct`) − score(`none`) — is reading needed at all?
- **grounding** = score(`correct`) − score(`swapped`) — does behaviour follow the manual's
  *content*, not just benefit from text being present? (the killer test)

An agent is "grounded" iff reading-necessity > 0 **and** grounding > 0 (ideally a wrong
manual actively *misleads* it, score(`swapped`) ≤ score(`none`)).

## Design at a glance

- **Base:** the original Crafter (Python/numpy, gym), framework-agnostic — no torch/jax in
  the env core (see [ADR 0001](knowledge/decisions/0001-build-on-crafter-not-craftax.md)).
- **Mandatory-reading mechanisms** (independently toggleable): R1 randomized recipes,
  R2 referent swap, R3 hidden dynamics.
- **Interface:** Gymnasium env, observation `Dict{ "image": Box(64,64,3), "manual": <text> }`,
  Crafter's 17 discrete actions, deterministic seeds.
- **Baselines shipped:** no-text RL (lower bound), EMMA-style text-conditioned RL, LDD,
  and an oracle (upper bound).

## Relationship to the world-model research project

This repo is a **standalone tool domain**. The sibling
[`world-model`](https://github.com/davidverholen/world-model-lab) research project is one *consumer* and **authored the
requirements** (it identified the "RTFM paradigm in a rich Crafter world" gap from its
language-grounding thread). The requirements live here, in
[`knowledge/design/requirements.md`](knowledge/design/requirements.md), as this repo's own
source of truth; the env is built to that spec.

## Development

```bash
uv sync                                   # install (once the env is implemented)
uv run pytest -q                          # tests
uv run ruff check . && uv run ruff format .   # lint/format
```

Python 3.12, uv-managed. The env core stays free of deep-learning dependencies.

## License

MIT — see [LICENSE](LICENSE).
