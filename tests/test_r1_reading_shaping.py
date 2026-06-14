"""Reading-gated dense shaping for ignition (handoff HO-0007, experiment 0007).

`one_shot` (HO-0006) made reading mandatory but training too sparse for a from-scratch learner
to ignite. `reading_shaping_coef` adds a dense per-step reward for performing the DISPLAYED
manual's gesture. These tests prove the load-bearing properties: dense, reading-gated (a cycler
gains only chance), honest (off at eval, never changes the achievement), and search-proof (it
does not reopen the HO-0006 leak). Acceptance of *ignition* itself is world-model's (they train).
"""

from __future__ import annotations

import numpy as np

from crafter_rtfm import make_recipe_env, run_episode, split_seeds
from crafter_rtfm.harness import (
    _ACTION_INDEX,
    NoTextPolicy,
    OraclePolicy,
    SearchPolicy,
    _read_plan,
    evaluate,
)

EVAL = split_seeds("r1", "eval", 20)


class _SpamFollower:
    """Reads the DISPLAYED manual text and repeats its gesture every step (max reading density)."""

    def reset(self, obs, info):
        plan = _read_plan(obs.get("manual", ""))
        gesture = next(iter(plan.values())) if plan else []
        self._cyc = [_ACTION_INDEX[a] for a in gesture] or [0]
        self._i = 0

    def act(self, obs, info):
        action = self._cyc[self._i % len(self._cyc)]
        self._i += 1
        return action


def _episode_shaping(mode, policy_cls, *, coef, length, steps=20):
    totals = []
    for seed in EVAL:
        env = make_recipe_env(
            mode, stage=True, area=(16, 16), length=length, one_shot=True, reading_shaping_coef=coef
        )
        obs, info = env.reset(seed=seed)
        pol = policy_cls()
        pol.reset(obs, info)
        total = 0.0
        for _ in range(steps):
            obs, _r, term, trunc, info = env.step(pol.act(obs, info))
            total += info["reading_shaping"]
            if term or trunc:
                break
        totals.append(total)
    return float(np.mean(totals))


def test_shaping_is_dense_and_reading_gated():
    reader = _episode_shaping("correct", _SpamFollower, coef=1.0, length=1)
    search = _episode_shaping("correct", SearchPolicy, coef=1.0, length=1)
    notext = _episode_shaping("none", NoTextPolicy, coef=1.0, length=1)
    assert reader >= 5.0, f"shaping must be DENSE for a reader (got {reader:.2f}/episode)"
    assert reader >= 5 * max(search, 1e-9), (
        f"reader must climb >> a cycler: {reader:.2f} vs {search:.2f}"
    )
    assert notext == 0.0, f"no-text (no manual to read) must get zero shaping: {notext:.2f}"


def test_shaping_does_not_grant_the_achievement():
    # The shaping must not reopen the HO-0006 search leak: an adaptive search policy earns reward
    # from shaping but still cannot earn the (one_shot) ACHIEVEMENT without reading.
    kw = {
        "stage": True,
        "area": (16, 16),
        "length": 2,
        "one_shot": True,
        "reading_shaping_coef": 1.0,
    }
    assert evaluate(make_recipe_env("none", **kw), SearchPolicy, EVAL) <= 0.05


def test_shaping_is_honest_off_and_never_changes_the_achievement():
    # coef=0 (the eval regime) -> zero shaping, and the achievement is identical with/without it.
    for coef in (0.0, 1.0):
        env = make_recipe_env(
            "correct", stage=True, area=(16, 16), length=2, one_shot=True, reading_shaping_coef=coef
        )
        score = run_episode(env, OraclePolicy(), seed=EVAL[0], max_steps=20)
        assert score == 1.0  # oracle still solves; shaping never inflates or deflates the gate
    off = make_recipe_env("correct", stage=True, area=(16, 16), length=1, reading_shaping_coef=0.0)
    obs, info = off.reset(seed=EVAL[0])
    for _ in range(5):
        obs, _r, _t, _tr, info = off.step(0)
        assert info["reading_shaping"] == 0.0


def test_shaping_reproducible_by_seed():
    def trace():
        env = make_recipe_env(
            "correct", stage=True, area=(16, 16), length=2, reading_shaping_coef=0.5
        )
        env.reset(seed=7)
        return [env.step(i % env.action_space.n)[4]["reading_shaping"] for i in range(10)]

    assert trace() == trace()
