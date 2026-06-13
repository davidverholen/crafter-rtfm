"""Gymnasium wrapper turning Crafter into a read-to-learn-dynamics env.

Observation = ``Dict{image, manual}`` (requirements §3.4): the pixel frame plus this
episode's text manual. P0 wraps vanilla Crafter with a dummy manual and converts the
old-gym 4-tuple into the gymnasium 5-tuple (recovering terminated vs truncated from
Crafter's ``discount``). The mandatory-reading mechanisms (R1 recipes, R2 referents, ...)
and the full correct/none/swapped/shuffled harness layer on top in later phases.

Design: knowledge/design/requirements.md; knowledge/concepts/read-to-learn-dynamics.md.
"""

from __future__ import annotations

import enum
from typing import Any

import crafter
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from crafter_rtfm.manual import MANUAL_CHARSET, DummyManualSource, Manual, ManualSource


class ManualMode(enum.Enum):
    """Which manual text the agent receives — the P0 slice of the harness (§3.5).

    ``CORRECT`` = this episode's true manual; ``NONE`` = empty text (the
    reading-necessity control). ``SWAPPED``/``SHUFFLED`` arrive with R1, when there are
    real per-episode facts to permute.
    """

    CORRECT = "correct"
    NONE = "none"


class CrafterRTFMEnv(gym.Env):
    """Crafter as a gymnasium ``Dict{image, manual}`` environment.

    Deterministic: ``reset(seed=s)`` reproduces both the world and the manual.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        *,
        manual_source: ManualSource | None = None,
        manual_mode: ManualMode | str = ManualMode.CORRECT,
        area: tuple[int, int] = (64, 64),
        view: tuple[int, int] = (9, 9),
        size: tuple[int, int] = (64, 64),
        length: int = 10000,
        reward: bool = True,
        max_manual_chars: int = 4096,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if size[0] != size[1]:
            # Crafter renders square frames; keep P0 square to avoid axis confusion.
            raise ValueError(f"size must be square for now, got {size}")
        # seed=None lets Crafter draw a random base seed per construction, so two envs
        # whose episodes are never explicitly seeded still sample independent worlds
        # (a fixed base would replay one frozen world/manual tape across processes and
        # bias any unseeded eval). reset(seed=s) below pins it for reproducibility.
        self._crafter = crafter.Env(
            area=area, view=view, size=size, reward=reward, length=length, seed=None
        )
        self._manual_source: ManualSource = manual_source or DummyManualSource()
        self._manual_mode = ManualMode(manual_mode)
        self._size = (int(size[0]), int(size[1]))
        self._manual: Manual | None = None
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(self._crafter.action_space.n)
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(0, 255, (self._size[1], self._size[0], 3), np.uint8),
                "manual": spaces.Text(
                    min_length=0, max_length=max_manual_chars, charset=MANUAL_CHARSET
                ),
            }
        )

    @property
    def action_names(self) -> list[str]:
        return list(self._crafter.action_names)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            # Crafter seeds world gen from hash((self._seed, self._episode)); pinning both
            # makes reset(seed=s) reproduce the world. (Reaching into these privates is the
            # only way Crafter exposes per-episode reseeding.)
            self._crafter._seed = int(seed)
            self._crafter._episode = 0
        image = self._crafter.reset()
        # Single entropy source: the manual rng is derived from Crafter's own
        # (base seed, episode) so the manual reproduces in lockstep with the world on
        # seeded resets and varies with it on unseeded ones. R1+ manual sources draw from
        # THIS rng — not self.np_random — to stay synchronized with the world.
        # default_rng over an int sequence is reproducible across processes (unlike builtin
        # hash of non-int objects).
        manual_rng = np.random.default_rng([self._crafter._seed, self._crafter._episode])
        self._manual = self._manual_source.generate(manual_rng)
        return self._obs(image), self._info({})

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        image, reward, done, info = self._crafter.step(int(action))
        # Crafter sets discount = 1 - float(dead); recover terminated (death) vs truncated
        # (episode length reached) from it.
        dead = float(info.get("discount", 1.0)) == 0.0
        terminated = bool(dead)
        truncated = bool(done and not dead)
        return self._obs(image), float(reward), terminated, truncated, self._info(info)

    def render(self) -> np.ndarray:
        return self._crafter.render()

    def _obs(self, image: np.ndarray) -> dict[str, Any]:
        assert self._manual is not None
        text = "" if self._manual_mode is ManualMode.NONE else self._manual.text
        return {"image": np.asarray(image, dtype=np.uint8), "manual": text}

    def _info(self, info: dict[str, Any]) -> dict[str, Any]:
        out = dict(info)
        # Structured ground truth travels in info for the oracle baseline + harness; it is
        # NOT in the observation, so a no-text/none agent cannot read the rules from it.
        out["manual_facts"] = dict(self._manual.facts) if self._manual else {}
        out["manual_mode"] = self._manual_mode.value
        return out
