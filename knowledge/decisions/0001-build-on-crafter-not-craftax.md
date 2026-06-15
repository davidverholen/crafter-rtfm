---
status: current
owner: crafter-rtfm
scope: local
sources: []
verified: true
last_reviewed: 2026-06-14
---

# 0001: Build on Crafter (not Craftax/JAX)

**Status:** proposed

## Context

This benchmark needs a rich, survival/tech-tree world to layer a per-episode text
"manual" over. Two serious bases exist:

- **Crafter** (Hafner 2021) — Python/numpy, gym interface, framework-agnostic; the wide
  PyTorch-ecosystem of agents (Dreamer ports, EMMA, IRIS, DIAMOND) targets it directly.
- **Craftax** — a JAX reimplementation with end-to-end JIT and massive throughput. The
  nearest prior-art instruction-following env, **CrafText**, is built on Craftax (JAX).

Our requirements demand a **framework-agnostic env core with zero deep-learning deps**
(`design/requirements.md` §2, §3.4) so PyTorch and JAX consumers alike can use it, and so
the verification harness stays a pure-Python layer over the engine.

## Decision

Build on the **original Crafter** (Python/numpy, gym), not Craftax/JAX.

## Consequences

- Env core stays framework-agnostic; consumers bring their own torch/jax.
- Direct reuse of the PyTorch-side reference agents we want as baselines (EMMA, LDD, Dreamer).
- We do **not** inherit Craftax's JAX throughput; acceptable — the env is a manual layer,
  and per-episode rule randomization + manual generation are cheap CPU-side numpy work.
- CrafText (Craftax/JAX) remains prior art to *steal designs from*, not a base to fork.
- Revisit only if env-stepping throughput becomes the binding constraint for baseline
  training (unlikely; baselines are the consumers' compute, not the env's).

## Links

[[requirements]] · QUEUE → CrafText.
Mirrors the world-model project's own PyTorch-over-JAX framework decision (same reasoning:
reuse the PyTorch reference ecosystem, value framework-agnosticism over peak throughput).
