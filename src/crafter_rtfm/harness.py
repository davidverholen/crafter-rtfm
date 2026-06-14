"""Verification harness (requirements §3.5) — the first-class grounding-measurement API.

Runs a policy over eval seeds and reports the two metrics that separate real grounding from
"text presence correlates with success":

- **reading-necessity** = score(correct) - score(none): is reading needed at all?
- **grounding**        = score(correct) - score(swapped): does behaviour follow the manual's
  *content* (not just benefit from text being present)? — the killer test.

Ships three scripted baseline policies. They are deliberately NOT learned: a scripted policy
*bounds best-case* behaviour, so "no-text earns ~0" bounds every no-text learner — a stronger
argument than a single RL run. Learned baselines (EMMA, LDD) come in P4.

This module imports only numpy + the env; it stays free of deep-learning deps (ADR 0001).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from crafter_rtfm import recipes, rituals, world_rituals
from crafter_rtfm.env import CrafterRTFMEnv, ManualMode

_ACTION_INDEX = {name: i for i, name in enumerate(rituals.ACTIONS)}
_ACTION_SET = set(rituals.ACTIONS)
_NAME_SET = set(rituals.RITUAL_NAMES)
_NOOP = _ACTION_INDEX["noop"]
_BACKTICK_RE = re.compile(r"`([a-z_]+)`")


def _read_plan(text: str) -> dict[str, list[str]]:
    """Parse a manual of ANY mechanism into name->action-sequence (the reader's eyes).

    Keeps only backticked tokens that are real action names, so recipe input resources
    (also backticked) are excluded and only the craft/gesture procedure remains.
    """
    plan: dict[str, list[str]] = {}
    for line in text.splitlines():
        names = [w for w in re.findall(r"[a-z_]+", line.lower()) if w in _NAME_SET]
        gesture = [t for t in _BACKTICK_RE.findall(line) if t in _ACTION_SET]
        if names and gesture:
            plan[names[0]] = gesture
    return plan


def _gestures(facts: dict[str, Any]) -> dict[str, list[str]]:
    """Normalize either facts schema to a name->gesture (action-sequence) map."""
    out: dict[str, list[str]] = {}
    for name, spec in facts.get("rituals", {}).items():
        out[name] = spec if isinstance(spec, list) else spec["gesture"]
    return out


def _plan_indices(ritual_map: dict[str, list[str]]) -> list[int]:
    """Flatten a name->sequence map into the action indices that perform every ritual."""
    plan: list[int] = []
    for seq in ritual_map.values():
        plan.extend(_ACTION_INDEX[a] for a in seq if a in _ACTION_INDEX)
    return plan


class Policy(Protocol):
    """A baseline policy: ``reset`` at episode start, then ``act`` each step."""

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None: ...

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> int: ...


class _PlanPolicy:
    """Executes a fixed plan of action indices, then idles on noop."""

    def __init__(self) -> None:
        self._plan: list[int] = []
        self._i = 0

    def _set_plan(self, plan: list[int]) -> None:
        self._plan, self._i = plan, 0

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> int:
        del obs, info
        if self._i < len(self._plan):
            action = self._plan[self._i]
            self._i += 1
            return action
        return _NOOP


class OraclePolicy(_PlanPolicy):
    """Upper bound: reads the structured rules directly from ``info`` and performs them."""

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        del obs
        self._set_plan(_plan_indices(_gestures(info.get("manual_facts", {}))))


class ManualReaderPolicy(_PlanPolicy):
    """The manual-conditioned agent: parses the DISPLAYED manual text and performs it.

    Reads only ``obs["manual"]`` — so it solves under a correct manual, does nothing under
    none, and is actively misled under swapped/shuffled (earning ~0). Its score-by-mode is
    exactly the reading-necessity / grounding signal.
    """

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        del info
        self._set_plan(_plan_indices(_read_plan(obs.get("manual", ""))))


class NoTextPolicy:
    """Lower bound: no access to the manual; commits to a fixed guessed trajectory.

    With per-episode randomized triggers held out from this fixed guess, it earns ~0 — and
    by the information argument no no-text learner can do better (the trigger is not in the
    observation). Deterministic given ``seed`` so the floor is reproducible.
    """

    def __init__(self, *, seed: int = 0, horizon: int = 64) -> None:
        rng = np.random.default_rng(seed)
        self._guess = [int(i) for i in rng.integers(len(rituals.ACTIONS), size=horizon)]
        self._i = 0

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        del obs, info
        self._i = 0

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> int:
        del obs, info
        action = self._guess[self._i % len(self._guess)]
        self._i += 1
        return action


class SearchPolicy:
    """Stronger, ADAPTIVE no-text lower bound: cycles candidate actions to brute-force the
    trigger from the within-episode reward — what a learned belief-updating agent can
    approximate, and what the non-adaptive :class:`NoTextPolicy` misses.

    On a staged env where the precondition persists and attempts are unlimited, this solves a
    short trigger without reading (the within-episode SEARCH leak, HO-0006 / experiment 0006).
    The ``one_shot`` env option defeats it: with one attempt, cycling cannot help.
    """

    def __init__(self, *, candidates: list[int] | None = None) -> None:
        self._cands = candidates or list(range(len(rituals.ACTIONS)))
        self._i = 0

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        del obs, info
        self._i = 0

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> int:
        del obs, info
        action = self._cands[self._i % len(self._cands)]
        self._i += 1
        return action


def swap_follow_rate(env: CrafterRTFMEnv, policy: Policy, seeds: list[int], length: int) -> float:
    """Fraction of episodes where the policy executes the DISPLAYED manual's procedure.

    Run under `swapped`, this is the literal swap-following criterion (ADR 0004): a grounding
    learner attends to the swapped manual's procedure tokens and performs them; a memorizer or
    spurious-cue learner does not. Compares the policy's first `length` actions to the displayed
    manual's gesture (`info["displayed_facts"]`).
    """
    hits = 0
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        policy.reset(obs, info)
        displayed = info.get("displayed_facts", {}).get("rituals", {})
        target = next(iter(displayed.values()))["gesture"] if displayed else []
        actions: list[str] = []
        for _ in range(length):
            action = policy.act(obs, info)
            actions.append(env.action_names[action])
            obs, _reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        hits += int(actions == list(target))
    return hits / len(seeds) if seeds else 0.0


def make_env(
    mode: ManualMode | str, *, n_rituals: int = 3, length: int = 4, **kw: Any
) -> CrafterRTFMEnv:
    """Build an R0 env in a given harness mode (one env, reset per seed across eval)."""
    return CrafterRTFMEnv(
        manual_source=rituals.RitualManualSource(n_rituals=n_rituals, length=length),
        manual_mode=mode,
        **kw,
    )


def run_episode(env: CrafterRTFMEnv, policy: Policy, seed: int, max_steps: int = 48) -> float:
    """Fraction of this episode's tutorial achievements the policy earns."""
    obs, info = env.reset(seed=seed)
    policy.reset(obs, info)
    possible = info["tutorial_possible"]
    if possible == 0:
        return 0.0
    for _ in range(max_steps):
        obs, _reward, terminated, truncated, info = env.step(policy.act(obs, info))
        if info["tutorial_score"] >= possible or terminated or truncated:
            break
    return info["tutorial_score"] / possible


def evaluate(
    env: CrafterRTFMEnv,
    policy_factory: Any,
    seeds: list[int],
    max_steps: int = 48,
) -> float:
    """Mean score of freshly-built policies over ``seeds`` (one env reused, reset per seed)."""
    return float(np.mean([run_episode(env, policy_factory(), s, max_steps) for s in seeds]))


@dataclass
class GroundingReport:
    """Scores per (policy, mode) plus the two grounding metrics (§3.5)."""

    oracle_correct: float
    reader_correct: float
    reader_none: float
    reader_swapped: float
    notext: float

    @property
    def reading_necessity(self) -> float:
        return self.reader_correct - self.reader_none

    @property
    def grounding(self) -> float:
        return self.reader_correct - self.reader_swapped

    def summary(self) -> str:
        return (
            f"oracle(correct)={self.oracle_correct:.2f}  "
            f"reader(correct)={self.reader_correct:.2f}  "
            f"reader(none)={self.reader_none:.2f}  "
            f"reader(swapped)={self.reader_swapped:.2f}  "
            f"no-text={self.notext:.2f}  ||  "
            f"reading-necessity={self.reading_necessity:.2f}  "
            f"grounding={self.grounding:.2f}"
        )


def grounding_report(
    seeds: list[int],
    *,
    n_rituals: int = 3,
    length: int = 4,
    max_steps: int = 48,
    area: tuple[int, int] = (16, 16),
) -> GroundingReport:
    """Run the full R0 ablation and return the grounding report (the gate's measurement).

    Defaults to a small world: the R0 ritual mechanism is independent of world size, so a
    small ``area`` makes the gate cheap (fast worldgen) without weakening it — it tests the
    reading property, not world richness.
    """
    correct = make_env(ManualMode.CORRECT, n_rituals=n_rituals, length=length, area=area)
    none = make_env(ManualMode.NONE, n_rituals=n_rituals, length=length, area=area)
    swapped = make_env(ManualMode.SWAPPED, n_rituals=n_rituals, length=length, area=area)
    return GroundingReport(
        oracle_correct=evaluate(correct, OraclePolicy, seeds, max_steps),
        reader_correct=evaluate(correct, ManualReaderPolicy, seeds, max_steps),
        reader_none=evaluate(none, ManualReaderPolicy, seeds, max_steps),
        reader_swapped=evaluate(swapped, ManualReaderPolicy, seeds, max_steps),
        notext=evaluate(correct, lambda: NoTextPolicy(), seeds, max_steps),
    )


def make_world_env(
    mode: ManualMode | str, *, n_rituals: int = 1, length: int = 3, stage: bool = True, **kw: Any
) -> CrafterRTFMEnv:
    """Build a WORLD-conditioned R0 env; ``stage`` arranges the precondition for the gate."""
    return CrafterRTFMEnv(
        manual_source=world_rituals.WorldRitualManualSource(n_rituals=n_rituals, length=length),
        manual_mode=mode,
        stage_context=stage,
        **kw,
    )


def make_recipe_env(
    mode: ManualMode | str, *, n_recipes: int = 1, length: int = 3, stage: bool = True, **kw: Any
) -> CrafterRTFMEnv:
    """Build an R1 randomized-recipe env; ``stage`` hands the recipe's inputs for the gate."""
    return CrafterRTFMEnv(
        manual_source=recipes.RecipeManualSource(n_recipes=n_recipes, length=length),
        manual_mode=mode,
        stage_context=stage,
        **kw,
    )


def recipe_grounding_report(
    seeds: list[int],
    *,
    n_recipes: int = 1,
    length: int = 3,
    max_steps: int = 48,
    area: tuple[int, int] = (16, 16),
) -> GroundingReport:
    """The env-STAGED R1 randomized-recipe ablation (experiment 0004)."""
    kw = {"n_recipes": n_recipes, "length": length, "stage": True, "area": area}
    correct = make_recipe_env(ManualMode.CORRECT, **kw)
    none = make_recipe_env(ManualMode.NONE, **kw)
    swapped = make_recipe_env(ManualMode.SWAPPED, **kw)
    return GroundingReport(
        oracle_correct=evaluate(correct, OraclePolicy, seeds, max_steps),
        reader_correct=evaluate(correct, ManualReaderPolicy, seeds, max_steps),
        reader_none=evaluate(none, ManualReaderPolicy, seeds, max_steps),
        reader_swapped=evaluate(swapped, ManualReaderPolicy, seeds, max_steps),
        notext=evaluate(correct, lambda: NoTextPolicy(), seeds, max_steps),
    )


def world_grounding_report(
    seeds: list[int],
    *,
    n_rituals: int = 1,
    length: int = 3,
    max_steps: int = 48,
    area: tuple[int, int] = (16, 16),
) -> GroundingReport:
    """The env-STAGED world-conditioned ablation (experiment 0003).

    Stages the ritual's precondition identically for every policy, so the only variable is
    manual access — a confound-free A/B (no scripted navigation). The no-text floor is
    measured WITH staging applied, so it honestly tests the maintainer's caveat that staging
    must not prime the state into tripping the achievement.
    """
    kw = {"n_rituals": n_rituals, "length": length, "stage": True, "area": area}
    correct = make_world_env(ManualMode.CORRECT, **kw)
    none = make_world_env(ManualMode.NONE, **kw)
    swapped = make_world_env(ManualMode.SWAPPED, **kw)
    return GroundingReport(
        oracle_correct=evaluate(correct, OraclePolicy, seeds, max_steps),
        reader_correct=evaluate(correct, ManualReaderPolicy, seeds, max_steps),
        reader_none=evaluate(none, ManualReaderPolicy, seeds, max_steps),
        reader_swapped=evaluate(swapped, ManualReaderPolicy, seeds, max_steps),
        notext=evaluate(correct, lambda: NoTextPolicy(), seeds, max_steps),
    )
