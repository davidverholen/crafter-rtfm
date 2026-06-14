"""R1 randomized recipes (read-to-learn-DYNAMICS) + the env-staged validation gate.

Gate = experiment 0004: with the recipe's inputs staged identically for every policy, oracle
SOLVES, no-text/none/swapped FAIL, reading-necessity = grounding ≥ 0.90. Hard CI assertion. A
companion test confirms that without staging (the agent does not hold the scrambled inputs)
even the oracle scores 0 — so the gate's solve is staging-enabled and the unstaged task
genuinely requires gathering the scrambled inputs.
"""

from __future__ import annotations

import numpy as np

from crafter_rtfm import (
    ManualReaderPolicy,
    OraclePolicy,
    evaluate,
    make_recipe_env,
    recipe_grounding_report,
    run_episode,
)
from crafter_rtfm import recipes as rc

EVAL_SEEDS = list(range(100, 120))


# --- mechanism -----------------------------------------------------------------------


def test_recipe_generate_parse_roundtrip():
    src = rc.RecipeManualSource(n_recipes=2, length=3)
    m = src.generate(np.random.default_rng([9, 1]))
    assert rc.parse_manual(m.text) == m.facts["rituals"]
    for spec in m.facts["rituals"].values():
        assert 1 <= len(spec["inputs"]) <= 2
        assert all(v in rc.INPUT_RESOURCES for v in spec["inputs"])
        assert len(spec["gesture"]) == 3
        assert all(a in rc.CRAFT_ACTIONS for a in spec["gesture"])


def test_recipe_satisfies_checks_counts():
    held = {"stone": 2, "coal": 1}
    assert rc.satisfies(held, {"stone": 2})
    assert rc.satisfies(held, {"stone": 1, "coal": 1})
    assert not rc.satisfies(held, {"stone": 3})
    assert not rc.satisfies(held, {"iron": 1})


def test_recipe_shuffle_is_derangement():
    facts = {
        "rituals": {
            "a": {"inputs": {"stone": 1}, "gesture": ["make_wood_pickaxe"]},
            "b": {"inputs": {"wood": 2}, "gesture": ["place_table"]},
            "c": {"inputs": {"coal": 1}, "gesture": ["make_iron_sword"]},
        }
    }
    wrong = rc.shuffle_rituals(facts, np.random.default_rng(0))
    assert set(wrong["rituals"]) == {"a", "b", "c"}
    assert all(wrong["rituals"][k] != facts["rituals"][k] for k in facts["rituals"])


# --- env integration -----------------------------------------------------------------


def test_recipe_oracle_solves_when_staged():
    assert run_episode(make_recipe_env("correct", stage=True), OraclePolicy(), seed=100) == 1.0


def test_recipe_reader_solves_correct_not_none_or_swapped():
    assert run_episode(make_recipe_env("correct", stage=True), ManualReaderPolicy(), 101) == 1.0
    assert run_episode(make_recipe_env("none", stage=True), ManualReaderPolicy(), 101) == 0.0
    assert run_episode(make_recipe_env("swapped", stage=True), ManualReaderPolicy(), 101) == 0.0


def test_recipe_facts_not_in_observation():
    obs, info = make_recipe_env("correct", stage=True).reset(seed=103)
    assert info["manual_facts"]["mechanism"] == rc.MECHANISM
    assert "manual_facts" not in obs


def test_recipe_staging_is_required():
    # Without staging the agent does not hold the scrambled inputs, so the recipe's precondition
    # fails and even the oracle (performing the right procedure) scores 0 -> the unstaged task
    # genuinely requires gathering the scrambled inputs (the read-to-learn-DYNAMICS content).
    unstaged = make_recipe_env("correct", stage=False, area=(16, 16))
    assert evaluate(unstaged, OraclePolicy, list(range(100, 110)), max_steps=12) == 0.0


# --- THE STAGED VALIDATION GATE (experiment 0004) ------------------------------------


def test_r1_recipe_staged_gate():
    report = recipe_grounding_report(EVAL_SEEDS)
    # Pre-registered thresholds (knowledge/experiments/0004-*). Do not weaken to pass.
    assert report.oracle_correct >= 0.95, f"oracle must SOLVE: {report.summary()}"
    assert report.notext <= 0.05, f"no-text must FAIL even when staged: {report.summary()}"
    assert report.reader_correct >= 0.95, f"reading must work: {report.summary()}"
    assert report.reader_correct >= report.notext + 0.5, f"must beat no-text: {report.summary()}"
    assert report.reader_none <= 0.05, f"none must FAIL: {report.summary()}"
    assert report.reader_swapped <= 0.05, f"swapped must FAIL: {report.summary()}"
    assert report.reading_necessity >= 0.90, f"reading-necessity: {report.summary()}"
    assert report.grounding >= 0.90, f"grounding: {report.summary()}"
