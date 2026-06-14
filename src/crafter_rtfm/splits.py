"""Train/test config splits over held-out manuals — the rung-4 consumer's API (HO-0005 item 4).

Episodes are split train/eval by a deterministic hash of their RULE CONTENT (the manual's
structured facts), so the two sets are **content-disjoint by construction**: a recipe/ritual in
the eval bucket can never appear as a training config, even if two seeds happen to generate the
same rule. This is the rigorous held-out guarantee a generalization test needs — stronger than
disjoint seed ranges, which only avoid content collisions probabilistically.

The seed -> config function here matches the env exactly: ``CrafterRTFMEnv.reset(seed)`` draws
this episode's rule from ``default_rng([seed, 1])``, and so does :func:`config_at`. So a seed
returned by :func:`split_seeds` for ``"eval"`` resets the env into an eval-bucket config.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import numpy as np

from crafter_rtfm.manual import ManualSource
from crafter_rtfm.recipes import RecipeManualSource
from crafter_rtfm.rituals import RitualManualSource
from crafter_rtfm.world_rituals import WorldRitualManualSource

# Mechanism name -> manual-source factory. Uses the DEFAULT source config; if an env is built
# with non-default source params, pass the same params through split_seeds(..., **source_kw) so
# the split's seed->config function matches the env's.
MECHANISMS: dict[str, Callable[..., ManualSource]] = {
    "r0": RitualManualSource,
    "r0world": WorldRitualManualSource,
    "r1": RecipeManualSource,
}


def config_signature(facts: dict[str, Any]) -> str:
    """Canonical, process-stable string of an episode's rule content (the split key)."""
    return json.dumps(facts.get("rituals", {}), sort_keys=True, default=str)


def config_at(mechanism: str, seed: int, **source_kw: Any) -> dict[str, Any]:
    """The rule ``facts`` the env produces at ``reset(seed)``.

    Matches the env, which draws this episode's rule from ``default_rng([seed, 1])``.
    """
    if mechanism not in MECHANISMS:
        raise KeyError(f"unknown mechanism {mechanism!r}; choices: {sorted(MECHANISMS)}")
    source = MECHANISMS[mechanism](**source_kw)
    return source.generate(np.random.default_rng([seed, 1])).facts


def split_of(facts: dict[str, Any], *, eval_fraction: float = 0.2, n_buckets: int = 1000) -> str:
    """Which split a config belongs to — a content hash bucketed so eval/train never overlap."""
    digest = int(hashlib.sha256(config_signature(facts).encode()).hexdigest(), 16)
    return "eval" if digest % n_buckets < eval_fraction * n_buckets else "train"


def split_seeds(
    mechanism: str,
    split: str,
    n: int,
    *,
    start: int = 0,
    eval_fraction: float = 0.2,
    **source_kw: Any,
) -> list[int]:
    """``n`` seeds whose episode config falls in ``split`` ('train'|'eval') — content-disjoint.

    Scans seeds from ``start`` upward, keeping those whose config hashes into the requested
    bucket. Deterministic. Reset the env with these seeds to draw train- vs eval-bucket episodes.
    """
    if split not in ("train", "eval"):
        raise ValueError("split must be 'train' or 'eval'")
    seeds: list[int] = []
    seed = start
    while len(seeds) < n:
        if split_of(config_at(mechanism, seed, **source_kw), eval_fraction=eval_fraction) == split:
            seeds.append(seed)
        seed += 1
    return seeds


def config_space_estimate(mechanism: str, samples: int = 2000, **source_kw: Any) -> int:
    """Distinct rule-configs among the first ``samples`` seeds — a lower bound on the space.

    A meaningful generalization test needs the config space ≫ the training set; if this returns
    ~``samples`` the space is at least that large (no collisions seen).
    """
    sigs = {config_signature(config_at(mechanism, s, **source_kw)) for s in range(samples)}
    return len(sigs)
