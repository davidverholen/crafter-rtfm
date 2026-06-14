"""crafter-rtfm: a read-the-manual-to-learn-the-dynamics grounding benchmark on Crafter.

See ``knowledge/design/requirements.md`` for the spec and ``knowledge/INDEX.md`` to
navigate the knowledge base. Public API + gymnasium ids are exported here.
"""

from __future__ import annotations

from gymnasium.envs.registration import register, registry

from crafter_rtfm.env import CrafterRTFMEnv, ManualMode
from crafter_rtfm.harness import (
    GroundingReport,
    ManualReaderPolicy,
    NoTextPolicy,
    OraclePolicy,
    evaluate,
    grounding_report,
    make_env,
    run_episode,
)
from crafter_rtfm.manual import (
    MANUAL_CHARSET,
    DummyManualSource,
    Manual,
    ManualSource,
)
from crafter_rtfm.rituals import RitualManualSource

__version__ = "0.1.0"

__all__ = [
    "MANUAL_CHARSET",
    "CrafterRTFMEnv",
    "DummyManualSource",
    "GroundingReport",
    "Manual",
    "ManualMode",
    "ManualReaderPolicy",
    "ManualSource",
    "NoTextPolicy",
    "OraclePolicy",
    "RitualManualSource",
    "evaluate",
    "grounding_report",
    "make_env",
    "run_episode",
]


def _register(env_id: str, **kwargs: object) -> None:
    if env_id not in registry:
        register(id=env_id, entry_point="crafter_rtfm.env:CrafterRTFMEnv", **kwargs)


# P0: vanilla Crafter + dummy manual on the Dict{image, manual} interface.
_register("CrafterRTFM-P0-v0", kwargs={"manual_mode": "correct"})
# R0: tutorial-gated hidden achievements (rituals). manual_source is supplied via kwargs so
# gymnasium.make builds it; the harness/gate construct envs directly for mode switching.
_register(
    "CrafterRTFM-R0-v0",
    kwargs={"manual_source": RitualManualSource(), "manual_mode": "correct"},
)
