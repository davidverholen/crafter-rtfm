"""Guard: the core stays framework-agnostic (ADR 0001/0002) — no torch/jax in core modules.

Runs in core CI (no torch needed). The learned baseline lives only under
`src/crafter_rtfm/baselines/` (the optional `[baselines]` extra), which this scan excludes.
"""

from __future__ import annotations

import pathlib

_CORE = pathlib.Path(__file__).resolve().parent.parent / "src" / "crafter_rtfm"
_FORBIDDEN = ("torch", "jax", "tensorflow")


def test_core_modules_have_no_deep_learning_imports():
    # Top-level core modules only; the baselines/ subpackage is the quarantined torch home.
    # Match both `import torch` and `from torch import ...`.
    offenders = {}
    for path in _CORE.glob("*.py"):
        text = path.read_text()
        hits = [d for d in _FORBIDDEN if f"import {d}" in text or f"from {d}" in text]
        if hits:
            offenders[path.name] = hits
    assert not offenders, f"core modules must not import a DL framework: {offenders}"


def test_baselines_is_a_separate_subpackage():
    # The quarantine's structural premise: baselines is a subdir, never imported by the core.
    assert (_CORE / "baselines").is_dir()
    assert "baselines" not in (_CORE / "__init__.py").read_text()
