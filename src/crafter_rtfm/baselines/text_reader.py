"""A thin text-conditioned reference learner (torch) — the stub that makes grounding bite.

The learner reads ONLY the manual text (never the structured facts) and emits an action per
step. It is a small **pointer** over manual tokens: at step t it attends to a manual token and
copies that token's *action identity*. So the only way it can produce the right action is to
attend to the right action-named token in the manual — i.e. to read. Trained by behaviour-
cloning the oracle's actions on train-disjoint seeds; the pointer rule (which token to attend
to at step t) must GENERALIZE to held-out scrambled recipes — it cannot be memorized.

Why this validates the benchmark (ADR 0004 / experiment 0005): on a learner, a high
score(correct) with score(swapped) low is NOT tautological (a memorizer or a spurious-cue
learner would not show it), and under a swapped manual the pointer attends to the *swapped*
procedure tokens and follows them — the literal swap-following criterion. This module is
torch-isolated: the core never imports it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from crafter_rtfm.recipes import RecipeManualSource
from crafter_rtfm.rituals import ACTIONS

_TOK_RE = re.compile(r"[a-z_]+|[0-9]+")
_ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
_NOOP = _ACTION_INDEX["noop"]
_PAD, _UNK = 0, 1


class Tokenizer:
    """Whitespace/symbol tokenizer with a fixed vocab built from the training manuals."""

    def __init__(self, texts: list[str]) -> None:
        vocab = {"<pad>": _PAD, "<unk>": _UNK}
        for text in texts:
            for word in _TOK_RE.findall(text.lower()):
                vocab.setdefault(word, len(vocab))
        self.vocab = vocab
        # action id for each vocab token (-1 if the token is not an action name) — this is the
        # pointer's copy table: attending to an action token emits that action.
        self.token_action = [_ACTION_INDEX.get(w, -1) for w in vocab]

    def encode(self, text: str) -> list[int]:
        return [self.vocab.get(w, _UNK) for w in _TOK_RE.findall(text.lower())]


class PointerReader(nn.Module):
    """Step-conditioned pointer: attend over manual tokens, copy the attended action identity."""

    def __init__(self, vocab_size: int, token_action: list[int], max_steps: int, dim: int = 32):
        super().__init__()
        self.max_steps = max_steps
        self.tok_emb = nn.Embedding(vocab_size, dim, padding_idx=_PAD)
        self.pos_emb = nn.Embedding(512, dim)
        self.ord_emb = nn.Embedding(max_steps, dim)  # ordinal of a token among action mentions
        self.step_emb = nn.Embedding(max_steps, dim)
        self.key = nn.Linear(dim, dim)
        self.query = nn.Linear(dim, dim)
        self.scale = 1.0 / math.sqrt(dim)
        # [V] action id per token; registered so it moves with the module / is saved.
        self.register_buffer("token_action", torch.tensor(token_action, dtype=torch.long))

    def forward(self, ids: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        # ids [B,T], step [B] -> action logits [B, n_actions].
        act_of_tok = self.token_action[ids]  # [B,T]; -1 for non-action tokens
        # Ordinal of each token among the action mentions so far (position-invariant), so the
        # step query can select "the t-th action mentioned" regardless of where it sits.
        ordinal = (torch.cumsum((act_of_tok >= 0).long(), dim=1) - 1).clamp(0, self.max_steps - 1)
        pos = torch.arange(ids.shape[1], device=ids.device)
        emb = self.tok_emb(ids) + self.pos_emb(pos)[None] + self.ord_emb(ordinal)
        scores = (self.key(emb) @ self.query(self.step_emb(step)).unsqueeze(-1)).squeeze(-1)
        scores = scores * self.scale
        scores = scores.masked_fill(ids == _PAD, float("-inf"))  # ignore padding
        n_actions = len(ACTIONS)
        targets = torch.arange(n_actions, device=ids.device)
        # [B,T,A] mask: token t names action a; scatter token scores to their action via logsumexp
        mask = act_of_tok.unsqueeze(-1) == targets
        masked = scores.unsqueeze(-1).masked_fill(~mask, float("-inf"))
        return torch.logsumexp(masked, dim=1)  # [B,A]; -inf for actions absent from the manual


@dataclass
class TrainedReader:
    """A trained pointer reader + its tokenizer (the artifact a LearnedReaderPolicy wraps)."""

    model: PointerReader
    tokenizer: Tokenizer
    length: int

    @torch.no_grad()
    def action_at(self, manual: str, step: int) -> int:
        ids = self.tokenizer.encode(manual)
        if not any(self.tokenizer.token_action[i] >= 0 for i in ids):
            return _NOOP  # no action token to point at (e.g. empty/none manual)
        ids_t = torch.tensor([ids], dtype=torch.long)
        step_t = torch.tensor([min(step, self.length - 1)], dtype=torch.long)
        return int(self.model(ids_t, step_t).argmax(-1).item())

    def policy(self) -> LearnedReaderPolicy:
        return LearnedReaderPolicy(self)


def _bc_dataset(train_seeds: list[int], length: int, n_recipes: int) -> tuple[list[str], list]:
    """Behaviour-cloning data: (manual, step, oracle action) from text only (facts withheld).

    Manuals are generated directly from the same generative process the env uses (same
    RecipeManualSource config and the same per-episode rng, default_rng([seed, 1])), so no env
    stepping is needed for training. Train (1000..1255) and eval (100..119) seeds are disjoint
    *ranges*, so their recipes differ. For a content-disjoint held-out guarantee (rigorous even
    against rule collisions), use crafter_rtfm.splits.split_seeds (HO-0005).
    """
    src = RecipeManualSource(n_recipes=n_recipes, length=length)
    texts: list[str] = []
    samples: list[tuple[int, int, int]] = []  # (text index, step, action index)
    for seed in train_seeds:
        manual = src.generate(np.random.default_rng([seed, 1]))
        idx = len(texts)
        texts.append(manual.text)
        for spec in manual.facts["rituals"].values():
            for step, action in enumerate(spec["gesture"]):
                samples.append((idx, step, _ACTION_INDEX[action]))
    return texts, samples


def train_reader(
    train_seeds: list[int],
    *,
    length: int = 3,
    n_recipes: int = 1,
    dim: int = 32,
    epochs: int = 400,
    lr: float = 1e-2,
    seed: int = 0,
) -> TrainedReader:
    """Train the pointer reader by behaviour-cloning the oracle from manual text (deterministic)."""
    torch.manual_seed(seed)
    texts, samples = _bc_dataset(train_seeds, length, n_recipes)
    tok = Tokenizer(texts)

    encoded = [tok.encode(t) for t in texts]
    width = max(len(e) for e in encoded)
    padded = torch.tensor([e + [_PAD] * (width - len(e)) for e in encoded], dtype=torch.long)

    rows = torch.tensor([s[0] for s in samples], dtype=torch.long)
    steps = torch.tensor([s[1] for s in samples], dtype=torch.long)
    targets = torch.tensor([s[2] for s in samples], dtype=torch.long)
    ids = padded[rows]

    model = PointerReader(len(tok.vocab), tok.token_action, max_steps=length, dim=dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(ids, steps), targets)
        loss.backward()
        opt.step()
    model.eval()
    return TrainedReader(model=model, tokenizer=tok, length=length)


class LearnedReaderPolicy:
    """Adapts a TrainedReader to the harness Policy interface (reads obs['manual'] only)."""

    def __init__(self, trained: TrainedReader) -> None:
        self._trained = trained
        self._manual = ""
        self._t = 0

    def reset(self, obs: dict[str, Any], info: dict[str, Any]) -> None:
        del info
        self._manual = obs.get("manual", "")
        self._t = 0

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> int:
        del obs, info
        action = self._trained.action_at(self._manual, self._t)
        self._t += 1
        return action
