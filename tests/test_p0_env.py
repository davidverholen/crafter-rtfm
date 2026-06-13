"""P0 validation: Crafter wrapped as a gymnasium Dict{image, manual} env, end-to-end.

P0's gate (requirements §7) is simply that the env runs end-to-end on the gym interface
with a (dummy) manual and is reproducible. The mandatory-reading gate is P1.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import crafter_rtfm  # noqa: F401  (import registers the gymnasium ids)
from crafter_rtfm import CrafterRTFMEnv, DummyManualSource, ManualMode


def test_registered_make_runs_end_to_end():
    env = gym.make("CrafterRTFM-P0-v0")
    obs, info = env.reset(seed=0)
    assert set(obs) == {"image", "manual"}
    assert obs["image"].shape == (64, 64, 3)
    assert obs["image"].dtype == np.uint8
    assert isinstance(obs["manual"], str) and obs["manual"]
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert isinstance(reward, float)
        assert obs in env.observation_space
        if terminated or truncated:
            obs, info = env.reset()
    env.close()


def test_obs_in_observation_space():
    env = CrafterRTFMEnv()
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert env.action_space.n == 17


def test_passive_env_checker():
    # gymnasium's strict checker: spaces, 5-tuple, seeding reproducibility, render.
    check_env(CrafterRTFMEnv(render_mode="rgb_array"), skip_render_check=False)


def test_determinism_same_seed():
    a, b = CrafterRTFMEnv(), CrafterRTFMEnv()
    oa, _ = a.reset(seed=42)
    ob, _ = b.reset(seed=42)
    assert np.array_equal(oa["image"], ob["image"])
    assert oa["manual"] == ob["manual"]
    for _ in range(10):
        sa, sb = a.step(2), b.step(2)
        assert np.array_equal(sa[0]["image"], sb[0]["image"])
        assert (sa[1], sa[2], sa[3]) == (sb[1], sb[2], sb[3])


def test_different_seed_differs():
    env = CrafterRTFMEnv()
    o0, _ = env.reset(seed=0)
    o1, _ = env.reset(seed=123)
    assert not np.array_equal(o0["image"], o1["image"])


def test_unseeded_envs_sample_independently():
    # Two envs whose episodes are never explicitly seeded must not replay one frozen
    # world tape (else unseeded evals are correlated artifacts of a single seed lineage).
    a, b = CrafterRTFMEnv(), CrafterRTFMEnv()
    oa, _ = a.reset()
    ob, _ = b.reset()
    assert not np.array_equal(oa["image"], ob["image"])


def test_none_mode_empty_manual():
    env = CrafterRTFMEnv(manual_mode="none")
    obs, _ = env.reset(seed=0)
    assert obs["manual"] == ""
    assert env.observation_space.contains(obs)


def test_correct_mode_has_manual_text():
    env = CrafterRTFMEnv(manual_mode=ManualMode.CORRECT)
    obs, _ = env.reset(seed=0)
    assert obs["manual"] == DummyManualSource.TEXT


def test_truncation_at_length():
    env = CrafterRTFMEnv(length=1)
    env.reset(seed=0)
    _, _, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated


def test_manual_facts_in_info_not_obs():
    # The structured ground truth must travel in info (for oracle/harness), never in the
    # observation — else a none/no-text agent could read the rules without the manual.
    env = CrafterRTFMEnv()
    obs, info = env.reset(seed=0)
    assert "manual_facts" in info
    assert "manual_facts" not in obs
