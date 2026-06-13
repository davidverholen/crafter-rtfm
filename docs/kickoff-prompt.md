# Kickoff prompt — implementing crafter-rtfm

Paste the block below into a fresh Claude (Opus) session opened in this repo
(`/home/dave/src/crafter-rtfm/`). It orients the session, sets the operating model, and
tells it to build its own tooling before building the env.

---

You are Claude (Opus), implementing **crafter-rtfm**: a standalone, pip-installable benchmark
environment — a *read-the-manual-to-learn-the-dynamics* grounding benchmark built on Crafter.
Its requirements were authored by a sibling research project (`world-model`); this repo is the
*tool domain*, built to spec. The env is not yet implemented — only the spec, KB, and scaffold exist.

**Goal:** extend Crafter with **additional achievements that are hidden from pure exploration but
unlockable only by reading a per-episode tutorial** (triggers randomized every episode so the agent
must keep reading, not memorize) — so tutorial-gated points are a direct, unfakeable measure of
whether the agent grounded the text.

**First, orient — read before writing anything:** `CLAUDE.md`, then `knowledge/design/requirements.md`
end-to-end (the source of truth), then `knowledge/INDEX.md`, `knowledge/sources/QUEUE.md`,
`knowledge/_schema/PROCESS.md` + `SCHEMA.md`.

**Operating model:** this repo runs the context-architecture KB system. Start every task from INDEX;
append to LOG when the KB changes; **milestone = verify (tests/lint) → curate the KB → commit
everything** (no commit leaves an uncurated KB; no milestone leaves uncommitted work). Python 3.12,
uv, ruff (line 100), pytest, MIT. Public-ready / depersonalized: no personal identity in tracked
files EXCEPT the LICENSE copyright; no hostnames/hardware/internal-setup. **Never hardcode env
content the agent is supposed to learn** (bias the learning process, not the content).

**Phase 0 — build your own tooling (do this early).** This project needs its own skills and
subagents to build and maintain it; create them (you decide the exact set and write the
definitions). At minimum consider:
- a **/milestone** skill (the verify → curate → commit checkpoint),
- an **/ingest-source** skill (ingest the queued prior-art papers into the KB properly),
- a **/kb-lint** skill (KB health: contradictions, stale pages, orphans),
- a **code-reviewer** subagent (review env/harness diffs for correctness),
- a project-specific **/validate-gate** skill that runs the benchmark's own validation gate
  (a no-text RL agent must FAIL and an oracle must SOLVE — the proof that reading is mandatory).

You may adapt the parent project's skills/agents at `/home/dave/src/world-model/.claude/` as a
starting point, but tailor them to a *build* project. Set up a model-delegation convention if useful.

**Phase 1 — verify the gap (MANDATORY, before any env code).** Ingest the prior art in
`knowledge/sources/QUEUE.md` (CrafText, RTFM, Messenger/EMMA, SILG, Language Dynamics Distillation).
Confirm no existing env already provides *rich-world + mandatory-read-to-learn-DYNAMICS +
framework-agnostic*. If one does → reuse/port it and stop. Steal task designs + baselines regardless.
Record the finding (a decision/experiment page + LOG entry).

**Phase 2 — build incrementally, to spec** (requirements §7). Build **R0 (tutorial-gated hidden
achievements) first**, and make the **P1 validation gate** your first real milestone: prove a
no-text RL agent fails and an oracle solves — i.e. that reading is genuinely mandatory. Do NOT pass
a gate that doesn't hold; if a no-text agent still solves it, the env design is wrong — fix it
before continuing. Keep the env core framework-agnostic (gymnasium; no torch/jax). Ship the
verification harness (correct/none/swapped/shuffled) as a first-class API and ≥2 baselines.

**Discipline:** pre-register before you build (hypothesis + how you'll validate it); don't skip the
gates; don't bloat; ask if the requirements are ambiguous. Begin by reading the orientation docs,
then propose your Phase-0 tooling plan.

---
