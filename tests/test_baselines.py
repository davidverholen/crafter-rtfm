"""The learnable stub (experiment 0005) — does a LEARNER follow the swapped manual?

This is the validation that makes the grounding metric non-vacuous (ADR 0004): on a scripted
reader, grounding is tautological; on a learner that could have memorized or found a spurious
cue, score(correct) ≫ score(swapped) and swap-following are real evidence of grounding.

Skipped when torch is absent — this test (and the learner) never run in core CI.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from crafter_rtfm import evaluate, make_recipe_env  # noqa: E402
from crafter_rtfm.baselines import train_reader  # noqa: E402
from crafter_rtfm.harness import swap_follow_rate  # noqa: E402

TRAIN_SEEDS = list(range(1000, 1256))  # 256 train seeds
EVAL_SEEDS = list(range(100, 120))  # held-out, disjoint from train


def test_learner_follows_swapped_manual():
    trained = train_reader(TRAIN_SEEDS, length=3, epochs=400, seed=0)
    kw = {"stage": True, "area": (16, 16)}
    correct = evaluate(make_recipe_env("correct", **kw), trained.policy, EVAL_SEEDS)
    none = evaluate(make_recipe_env("none", **kw), trained.policy, EVAL_SEEDS)
    swapped = evaluate(make_recipe_env("swapped", **kw), trained.policy, EVAL_SEEDS)
    follow = swap_follow_rate(make_recipe_env("swapped", **kw), trained.policy(), EVAL_SEEDS, 3)
    msg = (
        f"correct={correct:.2f} none={none:.2f} swapped={swapped:.2f} "
        f"grounding={correct - swapped:.2f} swap_follow={follow:.2f}"
    )
    # Pre-registered thresholds (knowledge/experiments/0005-*). Looser than the scripted gates
    # — this is a learner. Do not weaken to pass; a low grounding/swap-follow with high correct
    # is a FINDING (env memorizable), not a pass.
    assert correct >= 0.80, f"learner must read: {msg}"
    assert none <= 0.20, f"reading necessary: {msg}"
    assert correct - swapped >= 0.50, f"grounding bites on a learner: {msg}"
    assert follow >= 0.80, f"learner follows the SWAPPED manual: {msg}"
