"""Reading-necessity for an ADAPTIVE (vision/RL) learner — the within-episode search leak + the
one_shot fix (handoff HO-0006, experiment 0006).

The prior gates tested only a non-adaptive scripted no-text policy, so they missed that an
adaptive agent can brute-force a short staged trigger from the within-episode reward. These tests
reproduce that leak and prove `one_shot` closes it while reading stays necessary and sufficient.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from crafter_rtfm import make_recipe_env, recipes, split_seeds
from crafter_rtfm.harness import (
    ManualReaderPolicy,
    NoTextPolicy,
    OraclePolicy,
    SearchPolicy,
    evaluate,
    swap_follow_rate,
)

EVAL = split_seeds("r1", "eval", 20)


def test_within_episode_search_leak_exists_without_one_shot():
    # Motivation: an adaptive no-text agent brute-forces the length-1 trigger from the reward.
    leak = evaluate(
        make_recipe_env("none", stage=True, area=(16, 16), length=1), SearchPolicy, EVAL
    )
    assert leak >= 0.5, f"expected the search leak at length-1 without one_shot, got {leak:.2f}"


def test_one_shot_closes_the_search_leak():
    kw = {"stage": True, "area": (16, 16), "length": 2, "one_shot": True}
    search = evaluate(make_recipe_env("none", **kw), SearchPolicy, EVAL)
    notext = evaluate(make_recipe_env("none", **kw), NoTextPolicy, EVAL)
    assert search <= 0.05, f"adaptive no-text must FAIL under one_shot: {search:.2f}"
    assert notext <= 0.05, f"no-text must FAIL under one_shot: {notext:.2f}"


def test_reading_still_solves_and_follows_swap_under_one_shot():
    kw = {"stage": True, "area": (16, 16), "length": 2, "one_shot": True}
    assert evaluate(make_recipe_env("correct", **kw), OraclePolicy, EVAL) >= 0.95
    assert evaluate(make_recipe_env("correct", **kw), ManualReaderPolicy, EVAL) >= 0.95
    follow = swap_follow_rate(make_recipe_env("swapped", **kw), ManualReaderPolicy(), EVAL, 2)
    assert follow >= 0.80, f"reading agent must still follow the swapped manual: {follow:.2f}"


def test_gesture_not_statically_visually_inferable():
    # The required gesture must not be determinable from the observable staged state: across
    # configs, the best predictor of the gesture from the staged input-set is ~chance.
    src = recipes.RecipeManualSource(n_recipes=1, length=1)
    by_inputs: dict[frozenset, Counter] = defaultdict(Counter)
    n = 3000
    for s in range(n):
        spec = src.generate(np.random.default_rng([s, 1])).facts["rituals"]["offering"]
        by_inputs[frozenset(spec["inputs"])][spec["gesture"][0]] += 1
    best = sum(c.most_common(1)[0][1] for c in by_inputs.values()) / n
    assert best <= 0.25, (
        f"gesture is too predictable from the staged state (visual leak): {best:.3f}"
    )
