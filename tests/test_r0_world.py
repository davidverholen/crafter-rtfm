"""World-conditioned R0 (rich-world enrichment) + the env-staged validation gate.

Gate = experiment 0003: with the precondition staged identically for every policy, oracle
SOLVES, no-text/none/swapped FAIL, reading-necessity = grounding ≥ 0.90. Lives here as a hard
CI assertion. A companion test confirms the world condition is non-trivial (without staging,
even the oracle cannot satisfy it by standing still) — so the gate's solve is staging-enabled
and the unstaged task genuinely requires reaching the condition.
"""

from __future__ import annotations

import numpy as np

from crafter_rtfm import (
    ManualReaderPolicy,
    OraclePolicy,
    evaluate,
    make_world_env,
    run_episode,
    world_grounding_report,
)
from crafter_rtfm import world_rituals as wr

EVAL_SEEDS = list(range(100, 120))


# --- mechanism -----------------------------------------------------------------------


def test_world_generate_parse_roundtrip():
    src = wr.WorldRitualManualSource(n_rituals=2, length=3)
    m = src.generate(np.random.default_rng([9, 1]))
    assert wr.parse_manual(m.text) == m.facts["rituals"]
    for spec in m.facts["rituals"].values():
        assert set(spec["context"]) == {"facing", "time"}
        assert spec["context"]["facing"] in wr.FACING_MATERIALS
        assert len(spec["gesture"]) == 3
        assert all(not a.startswith("move_") for a in spec["gesture"])


def test_satisfies_requires_all_predicates():
    snap = {"facing": "stone", "time": "night", "holding": frozenset({"wood"})}
    assert wr.satisfies(snap, {"facing": "stone", "time": "night"})
    assert wr.satisfies(snap, {"holding": "wood"})
    assert not wr.satisfies(snap, {"facing": "tree"})
    assert not wr.satisfies(snap, {"facing": "stone", "time": "day"})


def test_shuffle_world_is_derangement():
    facts = {
        "rituals": {
            "a": {"context": {"time": "day"}, "gesture": ["do"]},
            "b": {"context": {"time": "night"}, "gesture": ["sleep"]},
            "c": {"context": {"facing": "tree"}, "gesture": ["noop"]},
        }
    }
    wrong = wr.shuffle_rituals(facts, np.random.default_rng(0))
    assert set(wrong["rituals"]) == {"a", "b", "c"}
    assert all(wrong["rituals"][k] != facts["rituals"][k] for k in facts["rituals"])


# --- env integration -----------------------------------------------------------------


def test_world_oracle_solves_when_staged():
    env = make_world_env("correct", stage=True)
    assert run_episode(env, OraclePolicy(), seed=100) == 1.0


def test_world_reader_solves_correct_not_none_or_swapped():
    assert run_episode(make_world_env("correct", stage=True), ManualReaderPolicy(), 101) == 1.0
    assert run_episode(make_world_env("none", stage=True), ManualReaderPolicy(), 101) == 0.0
    assert run_episode(make_world_env("swapped", stage=True), ManualReaderPolicy(), 101) == 0.0


def test_world_facts_not_in_observation():
    env = make_world_env("correct", stage=True)
    obs, info = env.reset(seed=103)
    assert info["manual_facts"]["mechanism"] == wr.MECHANISM
    assert "manual_facts" not in obs


def test_staging_is_required_world_condition_is_nontrivial():
    # Structural guarantee: the player spawns facing grass by day, so the spawn context must
    # NOT be a generable ritual requirement (else some unstaged episodes leak to a non-reading
    # agent). 'grass' is excluded from the facing vocab, so no context holds at spawn.
    assert "grass" not in wr.FACING_MATERIALS
    # Behavioural: without staging the oracle performs the right gesture but the world
    # condition (e.g. facing lava) never holds by standing still -> 0. The gate's solve is
    # therefore staging-enabled, and the unstaged task genuinely requires reaching the
    # condition (that solvability is for learned baselines, not a scripted navigator).
    unstaged = make_world_env("correct", stage=False, area=(16, 16))
    assert evaluate(unstaged, OraclePolicy, list(range(100, 110)), max_steps=12) == 0.0


# --- THE STAGED VALIDATION GATE (experiment 0003) ------------------------------------


def test_world_conditioned_staged_gate():
    report = world_grounding_report(EVAL_SEEDS)
    # Pre-registered thresholds (knowledge/experiments/0003-*). Do not weaken to pass.
    # Crucially, no-text is measured WITH staging applied to it too (maintainer's caveat).
    assert report.oracle_correct >= 0.95, f"oracle must SOLVE: {report.summary()}"
    assert report.notext <= 0.05, f"no-text must FAIL even when staged: {report.summary()}"
    assert report.reader_correct >= 0.95, f"reading must work: {report.summary()}"
    assert report.reader_correct >= report.notext + 0.5, f"must beat no-text: {report.summary()}"
    assert report.reader_none <= 0.05, f"none must FAIL: {report.summary()}"
    assert report.reader_swapped <= 0.05, f"swapped must FAIL: {report.summary()}"
    assert report.reading_necessity >= 0.90, f"reading-necessity: {report.summary()}"
    assert report.grounding >= 0.90, f"grounding: {report.summary()}"
