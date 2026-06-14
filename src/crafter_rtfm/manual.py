"""Per-episode manual generation: structured rules + their faithful text rendering.

The manual is the only channel carrying this episode's randomized rules, so reading it is
mandatory (knowledge/concepts/read-to-learn-dynamics.md). Each Manual keeps the structured
ground-truth ``facts`` alongside the rendered ``text`` so the verification harness and the
symbolic/oracle baselines can use the rules directly (requirements §3.3).

P0 ships only ``DummyManualSource`` (no randomized rules yet); the R1 recipe / R2 referent
sources slot in behind the same ``ManualSource`` protocol.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

# Manuals render to printable ASCII (letters, digits, punctuation, whitespace) — a
# permissive charset for the gymnasium Text observation space (its default is alphanumeric
# only, which would reject spaces and punctuation).
MANUAL_CHARSET = frozenset(string.printable)


@dataclass(frozen=True)
class Manual:
    """One episode's manual: the rendered ``text`` plus the ``facts`` it describes.

    ``facts`` is the machine-readable ground truth (recipes, triggers, referents) that
    ``text`` is a faithful surface form of. The harness permutes/compares ``facts``; the
    oracle baseline reads them directly. Keeping both side by side is required by §3.3.
    """

    text: str
    facts: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ManualSource(Protocol):
    """Generates one episode's :class:`Manual` from a per-episode rng.

    Implementations MUST be a pure function of ``rng`` (deterministic seed -> reproducible
    manual, §3.4). The env derives ``rng`` from the episode seed so the manual reproduces
    in lockstep with the world.
    """

    def generate(self, rng: np.random.Generator) -> Manual: ...

    def render_facts(self, facts: dict[str, Any], rng: np.random.Generator) -> str:
        """Render an arbitrary ``facts`` dict to manual text.

        The harness uses this for the ``shuffled`` mode (render this episode's rules with a
        wrong mapping). Must be consistent with :meth:`generate`'s rendering so a shuffled
        manual is format-identical to a real one.
        """
        ...


class DummyManualSource:
    """P0 placeholder: a constant manual with no randomized rules.

    Lets the env run end-to-end on the Dict{image, manual} interface before any
    mandatory-reading mechanism (R1+) exists. It carries no ``facts``, so it provides no
    grounding signal — which is the point of P0: there is nothing yet to ground.
    """

    TEXT = (
        "Crafter field manual. No special rules apply this episode. "
        "Gather wood, craft tools, place a table, and survive."
    )

    def generate(self, rng: np.random.Generator) -> Manual:
        del rng  # deterministic constant at P0; rng is part of the protocol for R1+.
        return Manual(text=self.TEXT, facts={})

    def render_facts(self, facts: dict[str, Any], rng: np.random.Generator) -> str:
        del facts, rng  # no structured rules at P0; the constant text is the only manual.
        return self.TEXT
