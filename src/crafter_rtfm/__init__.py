"""crafter-rtfm: a read-the-manual-to-learn-the-dynamics grounding benchmark on Crafter.

See ``knowledge/design/requirements.md`` for the spec and ``knowledge/INDEX.md`` to
navigate the knowledge base. Public API + gymnasium ids are exported here.
"""

from __future__ import annotations

from gymnasium.envs.registration import register, registry

from crafter_rtfm.env import CrafterRTFMEnv, ManualMode
from crafter_rtfm.manual import (
    MANUAL_CHARSET,
    DummyManualSource,
    Manual,
    ManualSource,
)

__version__ = "0.1.0"

__all__ = [
    "MANUAL_CHARSET",
    "CrafterRTFMEnv",
    "DummyManualSource",
    "Manual",
    "ManualMode",
    "ManualSource",
]

# P0: vanilla Crafter + dummy manual, end-to-end on the Dict{image, manual} interface.
# Later phases register CrafterRTFM-R1-v0, ... as the mandatory-reading mechanisms land.
if "CrafterRTFM-P0-v0" not in registry:
    register(
        id="CrafterRTFM-P0-v0",
        entry_point="crafter_rtfm.env:CrafterRTFMEnv",
        kwargs={"manual_mode": "correct"},
    )
