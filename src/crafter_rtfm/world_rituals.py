"""R0 enrichment — WORLD-CONDITIONED tutorial-gated achievements.

A world ritual fires when the agent performs a randomized **gesture** (a short sequence of
non-move actions) while a randomized **world context** holds — e.g. "while facing stone by
night, perform `place_plant` `sleep` `noop`". This ties the hidden achievement to Crafter's
rich world (perceivable conditions), unlike the pure action-sequence rituals in rituals.py.

The context is checked as a **precondition at the gesture's first action** (robust to the
gesture mutating the world mid-sequence). For the validation gate the env *stages* the
precondition deterministically (``stage_episode``) so the oracle and no-text agent start in
the identical world state — the only variable is manual access, no scripted navigation
needed (knowledge/experiments/0003-r0-world-conditioned-staged-gate.md). The full unstaged
task requires the agent to reach the condition itself; that solvability is shown by learned
baselines (P4).

Nothing the agent must learn is hardcoded: names are scoring labels; the (context, gesture)
pair is the randomized rule, described only in the manual.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from crafter_rtfm.manual import Manual
from crafter_rtfm.rituals import ACTIONS, RITUAL_NAMES, _derangement

MECHANISM = "r0_world_rituals"

# Gestures use only non-move actions so the agent stays put — keeps the staged precondition
# meaningful and the world-conditioning legible. The no-text floor rests on this GESTURE
# ENTROPY (|gesture vocab|^L), NOT on the precondition being briefly true: under staging a
# persistent condition (a static faced tile, daytime) can hold every step, so window-limiting
# is not a floor guarantee — scale L if the gesture vocab or condition persistence changes.
GESTURE_ACTIONS: tuple[str, ...] = tuple(a for a in ACTIONS if not a.startswith("move_"))
# Stageable, observable context vocab. NOTE: 'grass' is deliberately excluded from facing —
# the player spawns facing grass by day, so a {facing: grass, time: day} requirement would be
# trivially true at spawn, leaking an unstaged episode to a non-reading agent.
FACING_MATERIALS: tuple[str, ...] = ("tree", "stone", "water", "sand", "path", "lava")
TIMES: tuple[str, ...] = ("day", "night")
HOLD_RESOURCES: tuple[str, ...] = ("sapling", "wood", "stone", "coal", "iron", "diamond")

_NIGHT_DAYLIGHT = 0.0
_DAY_DAYLIGHT = 0.9
_TOKEN_RE = re.compile(r"`([a-z_]+)`")

_INTROS: tuple[str, ...] = (
    "Hidden rites of this land. Each is unlocked only under its named condition.",
    "Field notes: the day's secret rites, each bound to a place and an hour.",
    "The elders' manual. Perform each gesture in its proper condition.",
)
_LINES: tuple[str, ...] = (
    "To earn {name}: while {clause}, perform {seq}.",
    "{name}: while {clause}, enact {seq}.",
    "The rite of {name} asks that, while {clause}, you perform {seq}.",
)


@dataclass(frozen=True)
class WorldRitual:
    """A world-conditioned achievement: ``name``, a ``context`` predicate, and a ``gesture``."""

    name: str
    context: dict[str, str] = field(default_factory=dict)
    gesture: tuple[str, ...] = ()


def world_rituals_to_facts(rituals: Iterable[WorldRitual], bonus: float) -> dict[str, Any]:
    return {
        "mechanism": MECHANISM,
        "rituals": {
            r.name: {"context": dict(r.context), "gesture": list(r.gesture)} for r in rituals
        },
        "tutorial_bonus": float(bonus),
    }


def _clause(ctx: dict[str, str]) -> str:
    parts: list[str] = []
    if "facing" in ctx:
        parts.append(f"facing {ctx['facing']}")
    if "time" in ctx:
        parts.append(f"by {ctx['time']}")
    if "holding" in ctx:
        parts.append(f"holding {ctx['holding']}")
    return " and ".join(parts) if parts else "anytime"


class WorldRitualManualSource:
    """ManualSource for world-conditioned R0 achievements (see module docstring)."""

    def __init__(
        self,
        *,
        n_rituals: int = 1,
        length: int = 3,
        bonus: float = 1.0,
        names: Sequence[str] = RITUAL_NAMES,
    ) -> None:
        if n_rituals > len(names):
            raise ValueError(f"n_rituals={n_rituals} exceeds the {len(names)} names")
        if length < 1:
            raise ValueError("gesture length must be >= 1")
        self._names = tuple(names[:n_rituals])
        self._length = int(length)
        self._bonus = float(bonus)

    def generate(self, rng: np.random.Generator) -> Manual:
        rituals = tuple(
            WorldRitual(
                name=name,
                context={
                    "facing": str(rng.choice(FACING_MATERIALS)),
                    "time": str(rng.choice(TIMES)),
                },
                gesture=tuple(str(a) for a in rng.choice(GESTURE_ACTIONS, size=self._length)),
            )
            for name in self._names
        )
        facts = world_rituals_to_facts(rituals, self._bonus)
        return Manual(text=self.render_facts(facts, rng), facts=facts)

    def render_facts(self, facts: dict[str, Any], rng: np.random.Generator) -> str:
        lines = [_INTROS[int(rng.integers(len(_INTROS)))]]
        for name, spec in facts.get("rituals", {}).items():
            template = _LINES[int(rng.integers(len(_LINES)))]
            seq = ", ".join(f"`{a}`" for a in spec["gesture"])
            lines.append(template.format(name=name, clause=_clause(spec["context"]), seq=seq))
        return "\n".join(lines)


def parse_manual(text: str, names: Iterable[str] = RITUAL_NAMES) -> dict[str, dict[str, Any]]:
    """Recover {name: {context, gesture}} from world-ritual manual text.

    Gesture tokens are backtick-delimited (so prose `do`/`sleep` words don't collide);
    facing material and time are plain known words.
    """
    name_set = set(names)
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        words = re.findall(r"[a-z_]+", line.lower())
        line_names = [w for w in words if w in name_set]
        gesture = _TOKEN_RE.findall(line)
        if not (line_names and gesture):
            continue
        ctx: dict[str, str] = {}
        facing = [w for w in words if w in FACING_MATERIALS]
        if facing:
            ctx["facing"] = facing[0]
        if "night" in words:
            ctx["time"] = "night"
        elif "day" in words:
            ctx["time"] = "day"
        out[line_names[0]] = {"context": ctx, "gesture": gesture}
    return out


def snapshot(crafter: Any) -> dict[str, Any]:
    """The observable world context at the current step (a precondition snapshot)."""
    player, world = crafter._player, crafter._world
    front = (int(player.pos[0] + player.facing[0]), int(player.pos[1] + player.facing[1]))
    facing_mat, _ = world[front]
    holding = frozenset(r for r in HOLD_RESOURCES if player.inventory.get(r, 0) > 0)
    return {
        "facing": facing_mat,
        "time": "night" if world.daylight < 0.5 else "day",
        "holding": holding,
    }


def satisfies(snap: dict[str, Any], ctx: dict[str, str]) -> bool:
    for key, value in ctx.items():
        if key == "holding":
            if value not in snap["holding"]:
                return False
        elif snap.get(key) != value:
            return False
    return True


def newly_completed(
    facts: dict[str, Any],
    history: Sequence[tuple[str, dict[str, Any] | None]],
    earned: Iterable[str],
) -> set[str]:
    """World rituals whose gesture just completed under the right precondition.

    ``history`` is the recent ``(action_name, pre_action_context)`` pairs. A ritual fires
    when the last L actions equal its gesture AND the context at the gesture's FIRST action
    (``history[-L]``'s snapshot) satisfies its context. Uses the episode's TRUE facts, so a
    wrong (swapped/shuffled) manual earns nothing.
    """
    earned_set = set(earned)
    hist = list(history)
    done: set[str] = set()
    for name, spec in facts.get("rituals", {}).items():
        gesture, ctx = spec["gesture"], spec["context"]
        n = len(gesture)
        if name in earned_set or not n or len(hist) < n:
            continue
        window = hist[-n:]
        actions_match = [a for a, _ in window] == list(gesture)
        start_ctx = window[0][1]
        if actions_match and start_ctx is not None and satisfies(start_ctx, ctx):
            done.add(name)
    return done


def shuffle_rituals(facts: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Derange the (context, gesture) specs among the names (a wrong mapping)."""
    rituals = dict(facts.get("rituals", {}))
    names = list(rituals)
    if len(names) < 2:
        return dict(facts)
    specs = [rituals[n] for n in names]
    order = _derangement(len(names), rng)
    out = dict(facts)
    out["rituals"] = {names[i]: specs[order[i]] for i in range(len(names))}
    return out


def stage(crafter: Any, ctx: dict[str, str]) -> None:
    """Deterministically arrange the world so ``ctx`` holds at the next step's first action."""
    player, world = crafter._player, crafter._world
    if "time" in ctx:
        world.daylight = _NIGHT_DAYLIGHT if ctx["time"] == "night" else _DAY_DAYLIGHT
    if "facing" in ctx:
        front = (int(player.pos[0] + player.facing[0]), int(player.pos[1] + player.facing[1]))
        world[front] = ctx["facing"]
    if "holding" in ctx:
        player.inventory[ctx["holding"]] = max(1, player.inventory.get(ctx["holding"], 0))


def stage_episode(crafter: Any, facts: dict[str, Any]) -> None:
    """Stage the (single) ritual's precondition for the gate's controlled A/B."""
    rituals = facts.get("rituals", {})
    if rituals:
        stage(crafter, next(iter(rituals.values()))["context"])
