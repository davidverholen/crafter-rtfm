# Source Intake Queue

Unread material goes here, never directly into wiki pages (SCHEMA.md intake discipline).
Ingestion = `/ingest-source`: read → register in `SOURCES.md` → write paper page →
update affected pages → INDEX → LOG.

## GATE — verify the gap BEFORE building — ✅ CLEARED 2026-06-14

Per `design/requirements.md` §0: deep-verify (not 2 searches) that no existing env already
provides **rich-world + mandatory-read-to-learn-DYNAMICS + framework-agnostic**. If one
does → reuse/port it and stop. Otherwise, steal designs + baselines from the below.

**Outcome: gate PASSES — the gap is real.** All five sources below were read in full and
ingested (2026-06-14); none fills all three axes (the two load-bearing properties never
co-occur in any single env; SILG's authors name our exact project as future work). Full
record: experiment [`0001-verify-gap`](../experiments/0001-verify-gap.md); per-source
verdicts + what-to-steal on the `papers/` pages; the core distinction on the
[`read-to-learn-dynamics`](../concepts/read-to-learn-dynamics.md) concept page. Build
proceeds to P0. The list below is retained as the provenance of the ingested pages.

**KEY DISTINCTION to keep straight while reading:**
*instruction-following* (text = a **goal** to accomplish; e.g. CrafText) vs
*reading-to-learn-dynamics* (text = **the rules** of this episode; OUR target). Several of
these are the former; we want the latter.

## Prior art — grounded-language game environments & methods

- **CrafText** (arxiv:2505.11962; github AIRI-Institute/CrafText) — instruction-following
  benchmark built on **Craftax (JAX)**. Closest neighbour by world; *instruction-following*,
  not read-to-learn-dynamics, and JAX (we need PyTorch-friendly). Steal: task taxonomy,
  manual/instruction structure. Verify whether any subset is dynamics-reading.
- **RTFM — "Reading to Learn the Dynamics"** (Zhong et al., ICLR 2020; id ~1910.08210 to
  verify) — the paradigm namesake: agent must read a manual to learn env dynamics. Steal:
  the read-to-learn-dynamics formulation, referent/dynamics randomization, txt2π baseline.
- **Messenger / EMMA** (Hanjie et al., ICML 2021; id ~2101.07393 to verify) — referent-swap
  grounding + the EMMA entity↔text attention baseline. Steal: referent-swap protocol (gold-
  standard grounding test), EMMA as a shippable text-conditioned RL baseline.
- **SILG** (arxiv:2110.10661) — unified benchmark spanning several grounded-language games
  (RTFM, Messenger, NetHack, ALFWorld-like). Steal: the unified-interface design, shared
  eval conventions, which envs already cover read-to-learn-dynamics.
- **Language Dynamics Distillation (LDD)** (arxiv:2210.00066) — method: pretrain on
  annotated demos to ground language in dynamics, then RL. Ship as a stronger reference
  baseline (requirements §5).

## Notes

- Verify the `~` arXiv ids (RTFM, Messenger) at ingest time — they come from memory.
- The original **Crafter** (Hafner 2021) is the build base (ADR 0001), not queued as prior
  art to evaluate — it's the engine.
