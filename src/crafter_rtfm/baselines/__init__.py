"""Optional, torch-isolated reference learner (ADR 0002 / 0004).

NOT imported by the crafter-rtfm core or core CI. Install the extra:
``pip install crafter-rtfm[baselines]``.
The serious EMMA/LDD-style learned evaluation is the consumer's job; this is only the thin
reference learner that validates the central claim — that a *learner* (not a script) acquires
grounding and the swapped-manual metric detects it (knowledge/experiments/0005-*).
"""

from __future__ import annotations

from crafter_rtfm.baselines.text_reader import (
    LearnedReaderPolicy,
    TrainedReader,
    train_reader,
)

__all__ = ["LearnedReaderPolicy", "TrainedReader", "train_reader"]
