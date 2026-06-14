"""Rung-4 env-API surface (handoff HO-0005): the interface the world-model consumer needs.

Confirms items 1-6: raw manual text in obs (fixed per episode), privileged rule in info (not
obs), the four-mode harness, content-disjoint held-out splits, and seed reproducibility — plus
the acceptance smoke (an episode in each of the four modes against the train/test split).
"""

from __future__ import annotations

from crafter_rtfm import (
    ManualMode,
    config_at,
    config_signature,
    config_space_estimate,
    make_recipe_env,
    split_of,
    split_seeds,
)


def test_split_is_content_disjoint_and_matches_env():
    train = split_seeds("r1", "train", 60)
    eval_ = split_seeds("r1", "eval", 15)
    assert set(train).isdisjoint(eval_)
    tsig = {config_signature(config_at("r1", s)) for s in train}
    esig = {config_signature(config_at("r1", s)) for s in eval_}
    assert tsig.isdisjoint(esig)  # content-disjoint by construction, not just seed-range
    assert all(split_of(config_at("r1", s)) == "eval" for s in eval_)
    # the split's seed->config matches what the env actually produces at reset(seed)
    env = make_recipe_env("correct", stage=True, area=(16, 16))
    _, info = env.reset(seed=eval_[0])
    assert config_at("r1", eval_[0]) == info["manual_facts"]


def test_config_space_is_large_enough_for_generalization():
    # No (or almost no) collisions in 2000 seeds → the config space ≫ any training set.
    assert config_space_estimate("r1", 2000) >= 1900


def test_obs_info_contract():
    env = make_recipe_env("correct", stage=True, area=(16, 16))
    obs, info = env.reset(seed=split_seeds("r1", "eval", 1)[0])
    assert isinstance(obs["manual"], str) and obs["manual"]  # item 1: raw text
    assert "manual_facts" in info and "manual_facts" not in obs  # item 2: privileged
    assert "displayed_facts" in info
    # item 1: manual fixed across the episode
    manual0 = obs["manual"]
    for _ in range(3):
        obs, *_ = env.step(0)
    assert obs["manual"] == manual0


def test_seed_reproducible():
    a = make_recipe_env("correct", stage=True, area=(16, 16))
    b = make_recipe_env("correct", stage=True, area=(16, 16))
    oa, ia = a.reset(seed=7)
    ob, ib = b.reset(seed=7)
    assert oa["manual"] == ob["manual"]
    assert ia["manual_facts"] == ib["manual_facts"]


def test_four_mode_smoke_against_split():
    # The HO-0005 acceptance smoke: run an episode in each of the four modes on a held-out
    # (eval) seed. n_recipes=2 so `shuffled` is meaningful (derangeable).
    eval_seed = split_seeds("r1", "eval", 1, eval_fraction=0.2)[0]
    for mode in ManualMode:
        env = make_recipe_env(mode.value, stage=True, area=(16, 16), n_recipes=2)
        obs, info = env.reset(seed=eval_seed)
        obs, reward, terminated, truncated, info = env.step(0)
        assert isinstance(reward, float)
        assert isinstance(obs["manual"], str)
        assert "manual_facts" in info and "manual_facts" not in obs
