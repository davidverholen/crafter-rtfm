"""R0 — tutorial-gated ritual achievements: mechanism, harness, and the P1 validation gate.

The gate (experiment 0002) is the critical milestone: no-text FAILS, oracle SOLVES, a
manual-reader beats no-text, and a swapped manual costs points. If it does not hold, the env
design is wrong (requirements §7) — so it lives here as a hard CI assertion.
"""

from __future__ import annotations

import numpy as np

from crafter_rtfm import (
    CrafterRTFMEnv,
    ManualMode,
    ManualReaderPolicy,
    OraclePolicy,
    RitualManualSource,
    grounding_report,
    rituals,
    run_episode,
)

# Eval seeds, held out from anything a learner could train on (we use scripted policies, so
# disjointness is conceptual here — the point is the triggers are re-randomized per seed).
EVAL_SEEDS = list(range(100, 120))


# --- mechanism -----------------------------------------------------------------------


def test_generate_shape_and_reproducibility():
    src = RitualManualSource(n_rituals=3, length=4)
    m1 = src.generate(np.random.default_rng([7, 1]))
    m2 = src.generate(np.random.default_rng([7, 1]))
    assert m1.facts == m2.facts and m1.text == m2.text  # pure function of rng
    rmap = m1.facts["rituals"]
    assert len(rmap) == 3
    assert all(len(seq) == 4 for seq in rmap.values())
    assert all(a in rituals.ACTIONS for seq in rmap.values() for a in seq)


def test_render_parse_roundtrip():
    src = RitualManualSource(n_rituals=3, length=4)
    m = src.generate(np.random.default_rng([11, 1]))
    assert rituals.parse_manual(m.text) == m.facts["rituals"]


def test_newly_completed_detects_exact_suffix():
    facts = {"rituals": {"offering": ["do", "sleep", "noop"]}}
    assert rituals.newly_completed(facts, ["move_up", "do", "sleep", "noop"], set()) == {"offering"}
    assert rituals.newly_completed(facts, ["do", "sleep"], set()) == set()
    assert rituals.newly_completed(facts, ["do", "sleep", "noop"], {"offering"}) == set()


def test_shuffle_is_a_derangement():
    facts = {"rituals": {"a": [1], "b": [2], "c": [3]}}
    wrong = rituals.shuffle_rituals(facts, np.random.default_rng(0))
    assert set(wrong["rituals"]) == {"a", "b", "c"}
    assert all(wrong["rituals"][k] != facts["rituals"][k] for k in facts["rituals"])


# --- env integration -----------------------------------------------------------------


def test_oracle_solves_correct_mode():
    env = CrafterRTFMEnv(manual_source=RitualManualSource(), manual_mode="correct")
    assert run_episode(env, OraclePolicy(), seed=100) == 1.0


def test_reader_solves_correct_but_not_none_or_swapped():
    src = RitualManualSource()
    assert (
        run_episode(
            CrafterRTFMEnv(manual_source=src, manual_mode="correct"), ManualReaderPolicy(), seed=101
        )
        == 1.0
    )
    assert (
        run_episode(
            CrafterRTFMEnv(manual_source=src, manual_mode="none"), ManualReaderPolicy(), seed=101
        )
        == 0.0
    )
    assert (
        run_episode(
            CrafterRTFMEnv(manual_source=src, manual_mode="swapped"), ManualReaderPolicy(), seed=101
        )
        == 0.0
    )


def test_swapped_manual_is_valid_format_but_wrong():
    # swapped shows a different episode's manual: same names, (almost surely) different seqs.
    src = RitualManualSource()
    env = CrafterRTFMEnv(manual_source=src, manual_mode="swapped")
    obs, info = env.reset(seed=102)
    shown = rituals.parse_manual(obs["manual"])
    true = info["manual_facts"]["rituals"]
    assert set(shown) == set(true)  # same achievement names (valid format)
    assert shown != true  # but wrong triggers for this episode


def test_facts_not_in_observation():
    env = CrafterRTFMEnv(manual_source=RitualManualSource())
    obs, info = env.reset(seed=103)
    assert "manual_facts" in info and "manual_facts" not in obs


def test_manual_reproducible_across_modes():
    src = RitualManualSource()
    for mode in ManualMode:
        a = CrafterRTFMEnv(manual_source=src, manual_mode=mode)
        b = CrafterRTFMEnv(manual_source=src, manual_mode=mode)
        assert a.reset(seed=5)[0]["manual"] == b.reset(seed=5)[0]["manual"]


# --- THE VALIDATION GATE (experiment 0002) -------------------------------------------


def test_p1_mandatory_reading_gate():
    report = grounding_report(EVAL_SEEDS)
    # Pre-registered thresholds (knowledge/experiments/0002-*). Do not weaken to pass.
    assert report.oracle_correct >= 0.95, f"oracle must SOLVE: {report.summary()}"
    assert report.notext <= 0.05, f"no-text must FAIL: {report.summary()}"
    assert report.reader_correct >= 0.95, f"reading must work: {report.summary()}"
    assert report.reader_correct >= report.notext + 0.5, f"must beat no-text: {report.summary()}"
    assert report.reader_none <= 0.05, f"none must FAIL: {report.summary()}"
    assert report.reader_swapped <= 0.05, f"swapped must FAIL: {report.summary()}"
    assert report.reading_necessity >= 0.90, f"reading-necessity: {report.summary()}"
    assert report.grounding >= 0.90, f"grounding: {report.summary()}"
