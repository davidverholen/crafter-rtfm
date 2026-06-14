"""R1 — randomized recipes: the canonical read-to-learn-DYNAMICS mechanism.

The crafting recipe is scrambled per episode and stated only in the manual, so memorization is
structurally impossible (requirements §3.2 R1; knowledge/concepts/read-to-learn-dynamics.md).
A recipe = a required **input multiset** (held resources with counts) + a randomized **craft
procedure** (an ordered sequence of Crafter craft actions). Earning the recipe achievement
needs the inputs held and the procedure performed.

Design (knowledge/experiments/0004-r1-randomized-recipes-staged-gate.md): the *procedure* is
the discriminating content (a single craft can't gate — only 10 craft actions; the no-text
floor rests on the 17-action guess space, ≈1/17^L). The input
scramble ("2 stone not wood") is enforced by the env and stated in the manual, but is what the
**unstaged** learner task tests (the agent gathers the scrambled inputs); the staged gate
hands the inputs and proves reading the procedure is mandatory. Mirrors the world-conditioned
mechanism (knowledge/design/env-architecture.md): inventory-count precondition + craft gesture.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from crafter_rtfm.manual import Manual
from crafter_rtfm.rituals import ACTIONS, RITUAL_NAMES, _derangement

MECHANISM = "r1_recipes"

# Crafter's crafting verbs — the procedure alphabet (10: 4 place_* + 6 make_*).
CRAFT_ACTIONS: tuple[str, ...] = tuple(
    a for a in ACTIONS if a.startswith("make_") or a.startswith("place_")
)
_CRAFT_SET = set(CRAFT_ACTIONS)
# Resources a recipe can require (held, with counts).
INPUT_RESOURCES: tuple[str, ...] = ("wood", "stone", "coal", "iron", "sapling", "diamond")

_TOKEN_RE = re.compile(r"`([a-z_]+)`")
_COUNT_RE = re.compile(r"(\d+)\s*[x×]?\s*`([a-z_]+)`")

_INTROS: tuple[str, ...] = (
    "Forge-lore of this land. Each recipe is scrambled today — read it exactly.",
    "Field notes: the day's crafting recipes. The inputs and the steps both vary.",
    "The smith's manual. Hold the listed inputs, then perform the steps in order.",
)
_LINES: tuple[str, ...] = (
    "Recipe for {name}: hold {inputs}, then perform {seq}.",
    "{name}: with {inputs} in hand, craft {seq} in order.",
    "To prove the recipe for {name}, hold {inputs} and perform {seq}.",
)


@dataclass(frozen=True)
class Recipe:
    """A scrambled recipe: ``name``, required ``inputs`` (resource->count), craft ``procedure``."""

    name: str
    inputs: dict[str, int] = field(default_factory=dict)
    procedure: tuple[str, ...] = ()


def recipes_to_facts(recipes: Iterable[Recipe], bonus: float) -> dict[str, Any]:
    return {
        "mechanism": MECHANISM,
        # 'gesture' key reused so the env's generic trigger-length helpers apply.
        "rituals": {
            r.name: {"inputs": dict(r.inputs), "gesture": list(r.procedure)} for r in recipes
        },
        "tutorial_bonus": float(bonus),
    }


def _inputs_clause(inputs: dict[str, int]) -> str:
    return ", ".join(f"{count}x `{res}`" for res, count in inputs.items()) or "nothing"


class RecipeManualSource:
    """ManualSource for R1 scrambled recipes (see module docstring)."""

    def __init__(
        self,
        *,
        n_recipes: int = 1,
        length: int = 3,
        bonus: float = 1.0,
        names: Sequence[str] = RITUAL_NAMES,
    ) -> None:
        if n_recipes > len(names):
            raise ValueError(f"n_recipes={n_recipes} exceeds the {len(names)} names")
        if length < 1:
            raise ValueError("procedure length must be >= 1")
        self._names = tuple(names[:n_recipes])
        self._length = int(length)
        self._bonus = float(bonus)

    def generate(self, rng: np.random.Generator) -> Manual:
        recipes = tuple(
            Recipe(
                name=name,
                inputs=self._sample_inputs(rng),
                procedure=tuple(str(a) for a in rng.choice(CRAFT_ACTIONS, size=self._length)),
            )
            for name in self._names
        )
        facts = recipes_to_facts(recipes, self._bonus)
        return Manual(text=self.render_facts(facts, rng), facts=facts)

    def _sample_inputs(self, rng: np.random.Generator) -> dict[str, int]:
        k = int(rng.integers(1, 3))  # 1 or 2 distinct input resources
        chosen = rng.choice(INPUT_RESOURCES, size=k, replace=False)
        return {str(res): int(rng.integers(1, 4)) for res in chosen}  # count 1..3

    def render_facts(self, facts: dict[str, Any], rng: np.random.Generator) -> str:
        lines = [_INTROS[int(rng.integers(len(_INTROS)))]]
        for name, spec in facts.get("rituals", {}).items():
            template = _LINES[int(rng.integers(len(_LINES)))]
            seq = ", ".join(f"`{a}`" for a in spec["gesture"])
            lines.append(template.format(name=name, inputs=_inputs_clause(spec["inputs"]), seq=seq))
        return "\n".join(lines)


def parse_manual(text: str, names: Iterable[str] = RITUAL_NAMES) -> dict[str, dict[str, Any]]:
    """Recover {name: {inputs, gesture}} from recipe manual text.

    Inputs render as ``<count>x `<res>` `` and the procedure as backticked craft tokens; the
    count-prefixed tokens are inputs, the remaining backticked tokens are the procedure.
    """
    name_set = set(names)
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        line_names = [w for w in re.findall(r"[a-z_]+", line.lower()) if w in name_set]
        if not line_names:
            continue
        inputs = {res: int(count) for count, res in _COUNT_RE.findall(line)}
        # Procedure = backticked tokens that are real craft actions (matches the harness
        # reader's invariant, so the round-trip test guards what the gate relies on).
        gesture = [t for t in _TOKEN_RE.findall(line) if t in _CRAFT_SET and t not in inputs]
        if gesture:
            out[line_names[0]] = {"inputs": inputs, "gesture": gesture}
    return out


def snapshot(crafter: Any) -> dict[str, int]:
    """The agent's held resource counts (the recipe precondition)."""
    inv = crafter._player.inventory
    return {res: int(inv.get(res, 0)) for res in INPUT_RESOURCES}


def satisfies(held: dict[str, int], inputs: dict[str, int]) -> bool:
    return all(held.get(res, 0) >= count for res, count in inputs.items())


def newly_completed(
    facts: dict[str, Any],
    history: Sequence[tuple[str, dict[str, Any] | None]],
    earned: Iterable[str],
) -> set[str]:
    """Recipes whose craft procedure just completed while the inputs were held at its start."""
    earned_set = set(earned)
    hist = list(history)
    done: set[str] = set()
    for name, spec in facts.get("rituals", {}).items():
        procedure, inputs = spec["gesture"], spec["inputs"]
        n = len(procedure)
        if name in earned_set or not n or len(hist) < n:
            continue
        window = hist[-n:]
        if [a for a, _ in window] == list(procedure):
            held = window[0][1]
            if held is not None and satisfies(held, inputs):
                done.add(name)
    return done


def shuffle_rituals(facts: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Derange the (inputs, procedure) specs among the names (a wrong mapping)."""
    rituals = dict(facts.get("rituals", {}))
    names = list(rituals)
    if len(names) < 2:
        return dict(facts)
    specs = [rituals[n] for n in names]
    order = _derangement(len(names), rng)
    out = dict(facts)
    out["rituals"] = {names[i]: specs[order[i]] for i in range(len(names))}
    return out


def stage(crafter: Any, inputs: dict[str, int]) -> None:
    """Give the agent the recipe's required inputs (so the gate isolates reading the procedure)."""
    inv = crafter._player.inventory
    for res, count in inputs.items():
        inv[res] = max(int(inv.get(res, 0)), int(count))


def stage_episode(crafter: Any, facts: dict[str, Any]) -> None:
    """Stage the (single) recipe's inputs for the gate's controlled A/B."""
    rituals = facts.get("rituals", {})
    if rituals:
        stage(crafter, next(iter(rituals.values()))["inputs"])
