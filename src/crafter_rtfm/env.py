"""Gymnasium wrapper turning Crafter into a read-to-learn-dynamics env.

Observation = ``Dict{image, manual}`` (requirements §3.4): the pixel frame plus this
episode's text manual. Old-gym 4-tuple -> gymnasium 5-tuple (recovering terminated vs
truncated from Crafter's ``discount``). The env hosts the **R0 tutorial-gated achievements**
(rituals.py) and the **verification harness** (the ``ManualMode`` the manual text is shown
in): correct / none / swapped / shuffled (§3.5).

The episode's TRUE rules always drive scoring; ``ManualMode`` only changes which text the
agent reads — so a wrong (swapped/shuffled) manual earns nothing, the signal that makes
reading mandatory. Design: knowledge/design/env-architecture.md;
knowledge/concepts/read-to-learn-dynamics.md.
"""

from __future__ import annotations

import enum
from collections import deque
from typing import Any

import crafter
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from crafter_rtfm import recipes, rituals, world_rituals
from crafter_rtfm.manual import MANUAL_CHARSET, DummyManualSource, Manual, ManualSource

# Salts that derive the swapped/shuffled rngs from (seed, episode) — distinct from the world
# and true-manual rngs, deterministic, and reproducible across processes.
_SWAP_SALT = 104729
_SHUFFLE_SALT = 7919

# Mechanisms whose triggers are conditioned on a per-step world/inventory snapshot (they all
# expose snapshot / satisfies / newly_completed / shuffle_rituals / stage_episode). The
# action-only "r0_rituals" mechanism is handled as a special case (no context).
_CTX_MECHANISMS = {world_rituals.MECHANISM: world_rituals, recipes.MECHANISM: recipes}


def _gesture_len(spec: Any) -> int:
    """Length of a trigger, for either facts schema (action list or {..., gesture} spec)."""
    return len(spec) if isinstance(spec, list) else len(spec["gesture"])


def _max_trigger_len(facts: dict[str, Any]) -> int:
    specs = facts.get("rituals", {}).values()
    return max((_gesture_len(s) for s in specs), default=1)


def _detect(
    facts: dict[str, Any],
    history: deque[tuple[str, dict[str, Any] | None]],
    earned: set[str],
) -> set[str]:
    """Dispatch tutorial-achievement detection to the active mechanism."""
    mech = facts.get("mechanism")
    if mech == "r0_rituals":
        return rituals.newly_completed(facts, [a for a, _ in history], earned)
    mod = _CTX_MECHANISMS.get(mech)
    return mod.newly_completed(facts, list(history), earned) if mod else set()


def _gesture_of(facts: dict[str, Any]) -> list[str]:
    """The (single) ritual's gesture/procedure, for either facts schema (empty if none)."""
    rits = facts.get("rituals", {})
    if not rits:
        return []
    spec = next(iter(rits.values()))
    return list(spec if isinstance(spec, list) else spec["gesture"])


class ManualMode(enum.Enum):
    """Which manual text the agent receives — the verification harness (§3.5).

    ``CORRECT`` = this episode's true manual; ``NONE`` = empty text (reading-necessity
    control); ``SWAPPED`` = a valid-format manual from a *different* episode (same achievement
    names, wrong triggers); ``SHUFFLED`` = this episode's triggers under a wrong name mapping.
    Scoring always uses the TRUE rules — the mode only changes the displayed text.
    """

    CORRECT = "correct"
    NONE = "none"
    SWAPPED = "swapped"
    SHUFFLED = "shuffled"


class CrafterRTFMEnv(gym.Env):
    """Crafter as a gymnasium ``Dict{image, manual}`` env with R0 rituals + the harness.

    Deterministic: ``reset(seed=s)`` reproduces the world, the rules, and every manual mode.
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
        stage_context: bool = False,
        one_shot: bool = False,
        reading_shaping_coef: float = 0.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if size[0] != size[1]:
            # Crafter renders square frames; keep this square to avoid axis confusion.
            raise ValueError(f"size must be square for now, got {size}")
        # seed=None lets Crafter draw a random base seed per construction, so two envs whose
        # episodes are never explicitly seeded still sample independent worlds (a fixed base
        # would replay one frozen tape across processes and bias unseeded evals).
        # reset(seed=s) below pins it for reproducibility.
        self._crafter = crafter.Env(
            area=area, view=view, size=size, reward=reward, length=length, seed=None
        )
        self._manual_source: ManualSource = manual_source or DummyManualSource()
        self._manual_mode = ManualMode(manual_mode)
        self._size = (int(size[0]), int(size[1]))
        # Staging deterministically arranges a world-conditioned ritual's precondition at
        # reset, for the controlled-A/B validation gate (world_rituals.stage_episode).
        self._stage_context = bool(stage_context)
        # one_shot: the tutorial opportunity is forfeit after the first gesture-length window of
        # actions — the agent gets ONE attempt at the trigger. This closes the within-episode
        # SEARCH leak (a staged precondition + unlimited attempts lets an adaptive no-text agent
        # brute-force the trigger from the reward; HO-0006 / experiment 0006), so reading the
        # manual is the only way to act correctly on the first attempt. For the staged setting,
        # where no setup actions are needed (the precondition is handed to the agent).
        self._one_shot = bool(one_shot)
        # Training-time reading-gated shaping (HO-0007 / experiment 0007): a dense per-step reward
        # for performing the DISPLAYED manual's gesture in order. Reading-gated (the gesture is in
        # the text only, ⊥ vision/world), so a no-text/search policy gains only chance-level
        # shaping and cannot climb without reading; it does NOT change the achievement (still
        # one_shot, scored vs TRUE facts), so set it to 0 for the honest eval. Public + annealable.
        self.reading_shaping_coef = float(reading_shaping_coef)
        self._displayed_gesture: list[str] = []
        self._shaping_ptr = 0

        self._true_manual: Manual | None = None
        self._display_text: str = ""
        self._display_facts: dict[str, Any] = {}
        # History of (action_name, pre-action context snapshot); the snapshot is only taken
        # for world-conditioned mechanisms (else None).
        self._history: deque[tuple[str, dict[str, Any] | None]] = deque()
        self._earned: set[str] = set()
        self._actions_taken = 0
        self._one_shot_window = 1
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

        base, episode = self._crafter._seed, self._crafter._episode
        # Single entropy source: the true manual rng comes from Crafter's own (seed, episode)
        # so rules reproduce in lockstep with the world. R1+ sources draw from THIS rng, not
        # self.np_random. default_rng over an int sequence is reproducible across processes.
        self._true_manual = self._manual_source.generate(np.random.default_rng([base, episode]))
        self._display_text, self._display_facts = self._render_display(base, episode)

        if self._stage_context:
            mod = _CTX_MECHANISMS.get(self._true_manual.facts.get("mechanism"))
            if mod:
                mod.stage_episode(self._crafter, self._true_manual.facts)
        self._one_shot_window = _max_trigger_len(self._true_manual.facts)
        self._history = deque(maxlen=self._one_shot_window)
        self._earned = set()
        self._actions_taken = 0
        # Shaping targets the DISPLAYED manual's gesture (what the agent can read this episode).
        self._displayed_gesture = _gesture_of(self._display_facts)
        self._shaping_ptr = 0
        return self._obs(image), self._info({}, newly=set())

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        facts = self._true_manual.facts
        # Snapshot the world/inventory context BEFORE applying the action (the precondition for
        # a trigger starting now) — only for context-conditioned mechanisms.
        mod = _CTX_MECHANISMS.get(facts.get("mechanism"))
        pre_ctx = mod.snapshot(self._crafter) if mod else None
        image, reward, done, info = self._crafter.step(int(action))
        action_name = self.action_names[int(action)]
        # Detect tutorial achievements against the TRUE rules (independent of displayed mode).
        self._history.append((action_name, pre_ctx))
        self._actions_taken += 1
        # one_shot: only the first gesture-length window of actions can earn (then locked), so an
        # adaptive no-text agent cannot brute-force the trigger across the episode (HO-0006).
        locked = self._one_shot and self._actions_taken > self._one_shot_window
        newly = set() if locked else _detect(facts, self._history, self._earned)
        if newly:
            self._earned |= newly
            reward += self._true_manual.facts.get("tutorial_bonus", 0.0) * len(newly)
        # Reading-gated shaping: a dense reward for performing the DISPLAYED gesture in order.
        # Independent of the achievement (above), so it never inflates the eval metric (which
        # runs with coef = 0). See __init__.
        shaping = self._reading_shaping(action_name)
        reward += shaping
        # Crafter sets discount = 1 - float(dead); recover terminated (death) vs truncated
        # (episode length reached) from it.
        dead = float(info.get("discount", 1.0)) == 0.0
        terminated = bool(dead)
        truncated = bool(done and not dead)
        out = self._info(info, newly)
        out["reading_shaping"] = shaping
        return self._obs(image), float(reward), terminated, truncated, out

    def _reading_shaping(self, action_name: str) -> float:
        """Dense, reading-gated shaping: reward for advancing through the DISPLAYED gesture.

        Reading-gated: the displayed gesture is carried only by the manual text (it is ~chance
        from vision/world), so a no-text/search policy advances only by chance and cannot climb
        without reading. Empty under NONE (no manual to read).
        """
        if self.reading_shaping_coef <= 0.0 or not self._displayed_gesture:
            return 0.0
        if action_name == self._displayed_gesture[self._shaping_ptr]:
            self._shaping_ptr = (self._shaping_ptr + 1) % len(self._displayed_gesture)
            return self.reading_shaping_coef
        self._shaping_ptr = 0
        return 0.0

    def render(self) -> np.ndarray:
        return self._crafter.render()

    def _render_display(self, base: int, episode: int) -> tuple[str, dict[str, Any]]:
        """The manual (text, facts) shown to the agent this episode, per the harness mode.

        Returns the DISPLAYED facts too (what the agent was told) — needed to measure
        swap-following (does a learner execute the swapped manual?). Scoring still uses the
        TRUE facts; these are for analysis only and never enter the observation.
        """
        mode = self._manual_mode
        assert self._true_manual is not None
        if mode is ManualMode.NONE:
            return "", {}
        if mode is ManualMode.CORRECT:
            return self._true_manual.text, dict(self._true_manual.facts)
        if mode is ManualMode.SWAPPED:
            # A different episode's manual: same format, wrong triggers for this episode.
            other = self._manual_source.generate(np.random.default_rng([base, episode, _SWAP_SALT]))
            return other.text, dict(other.facts)
        # SHUFFLED: this episode's triggers under a wrong name mapping. Dispatch to the
        # mechanism's own shuffler (a no-op when there are <2 rituals to derange).
        rng = np.random.default_rng([base, episode, _SHUFFLE_SALT])
        facts = self._true_manual.facts
        mod = _CTX_MECHANISMS.get(facts.get("mechanism"), rituals)
        wrong = mod.shuffle_rituals(facts, rng)
        return self._manual_source.render_facts(wrong, rng), dict(wrong)

    def _obs(self, image: np.ndarray) -> dict[str, Any]:
        return {"image": np.asarray(image, dtype=np.uint8), "manual": self._display_text}

    def _info(self, info: dict[str, Any], newly: set[str]) -> dict[str, Any]:
        out = dict(info)
        assert self._true_manual is not None
        # Structured ground truth travels in info (for the oracle baseline + harness); it is
        # NOT in the observation, so a none/no-text agent cannot read the rules from it.
        out["manual_facts"] = dict(self._true_manual.facts)
        # The facts of the DISPLAYED manual (== true facts in correct mode; the swapped/shuffled
        # episode's facts otherwise). For swap-follow analysis only; never in the observation.
        out["displayed_facts"] = dict(self._display_facts)
        out["manual_mode"] = self._manual_mode.value
        # The tutorial-achievement score: the unfakeable grounding signal (§3.2 R0).
        out["tutorial_achievements"] = sorted(self._earned)
        out["tutorial_score"] = len(self._earned)
        out["tutorial_possible"] = len(self._true_manual.facts.get("rituals", {}))
        out["tutorial_newly"] = sorted(newly)
        return out
