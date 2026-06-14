"""R0 — tutorial-gated hidden achievements ("rituals"): the headline mandatory-reading
mechanism (requirements §3.2 R0; knowledge/concepts/read-to-learn-dynamics.md).

Each episode defines K hidden achievements with a **fixed name set** but a per-episode
**randomized trigger** — a short sequence of primitive actions (a "ritual"), described only
in that episode's manual. Performing the exact sequence earns the achievement plus a bonus
reward. Because the sequence is re-randomized every episode (and held out from training), no
exploration or memorization can earn it — only reading this episode's manual can. The
tutorial-achievement score is therefore an unfakeable grounding signal.

Action-sequence triggers are the cheapest mechanism that stands up the harness + validation
gate; world-conditioned triggers ("drop wood on stone at night, then sleep") are the
immediate enrichment (knowledge/design/env-architecture.md). Nothing the agent must learn is
hardcoded: the names are mere scoring labels, the trigger *content* is the randomized rule.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import crafter.constants
import numpy as np

from crafter_rtfm.manual import Manual

# Crafter's 17 primitive actions — the alphabet ritual triggers are drawn from.
ACTIONS: tuple[str, ...] = tuple(crafter.constants.actions)

# Evocative SCORING LABELS (not content the agent learns — the trigger sequence is the
# randomized content). A fixed set of slot names; only the sequences vary per episode, so a
# swapped manual misleads on the *same* achievements (RTFM/Messenger-style fixed slots).
RITUAL_NAMES: tuple[str, ...] = (
    "offering",
    "rain_dance",
    "star_vigil",
    "ember_rite",
    "moon_chant",
    "stone_communion",
    "harvest_song",
    "dawn_oath",
)

# Paraphrase variety lives in the PROSE; the action tokens are rendered verbatim inside
# backticks so the manual faithfully and unambiguously carries the trigger (tests wording
# robustness without needing a brittle NLP parser — `do`/`sleep` are real English words, so
# the backtick delimiter is what separates trigger tokens from prose).
_INTROS: tuple[str, ...] = (
    "Hidden rites of this land. Perform each exactly to earn its blessing.",
    "Field notes: secret rituals known only today. Follow each step in order.",
    "The elders' manual. Each rite below is unlocked by its precise gesture.",
)
_LINE_TEMPLATES: tuple[str, ...] = (
    "To earn {name}, perform in order: {seq}.",
    "{name}: enact the gesture {seq}.",
    "The rite of {name} asks, step by step, for {seq}.",
    "Unlock {name} by performing {seq} in that exact order.",
)

_TOKEN_RE = re.compile(r"`([a-z_]+)`")


@dataclass(frozen=True)
class Ritual:
    """A hidden achievement: a scoring ``name`` and its randomized trigger ``actions``."""

    name: str
    actions: tuple[str, ...]


def rituals_to_facts(rituals: Iterable[Ritual], bonus: float) -> dict[str, Any]:
    """Structured ground truth the oracle reads and the harness permutes (kept out of obs)."""
    return {
        "mechanism": "r0_rituals",
        "rituals": {r.name: list(r.actions) for r in rituals},
        "tutorial_bonus": float(bonus),
    }


class RitualManualSource:
    """ManualSource for R0 ritual achievements (see module docstring)."""

    def __init__(
        self,
        *,
        n_rituals: int = 3,
        length: int = 4,
        bonus: float = 1.0,
        actions: Sequence[str] = ACTIONS,
        names: Sequence[str] = RITUAL_NAMES,
    ) -> None:
        if n_rituals > len(names):
            raise ValueError(f"n_rituals={n_rituals} exceeds the {len(names)} ritual names")
        if length < 1:
            raise ValueError("ritual length must be >= 1")
        self._names = tuple(names[:n_rituals])  # fixed slots; only sequences randomize
        self._actions = tuple(actions)
        self._length = int(length)
        self._bonus = float(bonus)

    def generate(self, rng: np.random.Generator) -> Manual:
        # str() the tokens: rng.choice yields np.str_, which would leak into facts and
        # surprise strict-schema / non-JSON consumers in later phases.
        rituals = tuple(
            Ritual(name, tuple(str(a) for a in rng.choice(self._actions, size=self._length)))
            for name in self._names
        )
        facts = rituals_to_facts(rituals, self._bonus)
        return Manual(text=self.render_facts(facts, rng), facts=facts)

    def render_facts(self, facts: dict[str, Any], rng: np.random.Generator) -> str:
        rituals: dict[str, list[str]] = facts.get("rituals", {})
        intro = _INTROS[int(rng.integers(len(_INTROS)))]
        lines = [intro]
        for name, seq in rituals.items():
            template = _LINE_TEMPLATES[int(rng.integers(len(_LINE_TEMPLATES)))]
            rendered_seq = ", ".join(f"`{a}`" for a in seq)
            lines.append(template.format(name=name, seq=rendered_seq))
        return "\n".join(lines)


def parse_manual(text: str, names: Iterable[str] = RITUAL_NAMES) -> dict[str, list[str]]:
    """Recover the ritual triggers from manual text (the ManualReaderPolicy's eyes).

    One ritual per line: the line's ritual name (from the known pool) maps to the ordered
    action tokens rendered inside backticks. Robust to paraphrase since prose carries no
    backticked tokens.
    """
    name_set = set(names)
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        line_names = [w for w in re.findall(r"[a-z_]+", line.lower()) if w in name_set]
        tokens = _TOKEN_RE.findall(line)
        if line_names and tokens:
            out[line_names[0]] = tokens
    return out


def newly_completed(
    facts: dict[str, Any], history: Sequence[str], earned: Iterable[str]
) -> set[str]:
    """Tutorial achievements whose trigger the action ``history`` just completed.

    A ritual fires when the most-recent actions end with its exact sequence and it has not
    already been earned this episode. Detection uses the episode's TRUE ``facts`` regardless
    of which manual text was shown — so following a wrong (swapped/shuffled) manual earns
    nothing, which is what makes a wrong manual cost points.

    Precondition: rituals are assumed EQUAL length (as ``RitualManualSource`` produces them).
    With mixed lengths a shorter trigger that is a suffix of a longer one would fire
    spuriously alongside it — a future mixed-length variant must reject suffix-contained
    matches here, or it would grant unearned credit and corrupt the score.
    """
    rituals: dict[str, list[str]] = facts.get("rituals", {})
    earned_set = set(earned)
    hist = list(history)
    done: set[str] = set()
    for name, seq in rituals.items():
        if name in earned_set or not seq:
            continue
        if len(hist) >= len(seq) and hist[-len(seq) :] == list(seq):
            done.add(name)
    return done


def shuffle_rituals(facts: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Reassign this episode's trigger sequences among its names (a wrong mapping).

    Used by the ``shuffled`` harness mode: same vocabulary, deranged name->sequence mapping,
    so an agent that grounds names to sequences is actively misled.
    """
    rituals: dict[str, list[str]] = dict(facts.get("rituals", {}))
    names = list(rituals)
    if len(names) < 2:
        return dict(facts)
    seqs = [rituals[n] for n in names]
    order = _derangement(len(names), rng)
    shuffled = {names[i]: seqs[order[i]] for i in range(len(names))}
    out = dict(facts)
    out["rituals"] = shuffled
    return out


def _derangement(n: int, rng: np.random.Generator) -> list[int]:
    """A permutation of range(n) with no fixed point (so every mapping is actually wrong)."""
    while True:
        perm = list(rng.permutation(n))
        if all(perm[i] != i for i in range(n)):
            return perm
