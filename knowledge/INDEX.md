# Knowledge Base Index

One line per page. Updated on every ingest. Conventions: `_schema/SCHEMA.md`,
process: `_schema/PROCESS.md`, raw sources: `sources/SOURCES.md`, backlog: `sources/QUEUE.md`.

## Design & strategy

This project's own synthesis — the requirements/spec and build strategy (distinct from
the field-knowledge concepts; ADRs in Decisions record the frozen calls these elaborate).

- [requirements](design/requirements.md) — THE SPEC: read-to-learn-dynamics grounding benchmark on Crafter; mandatory-reading mechanisms (R1/R2/R3), manual generation, verification harness, baselines, phased build with the P1 gate (draft, source of truth)

## Concepts

Field knowledge — techniques and phenomena that hold independent of this project.
(Empty for now; grounded-language background gets ingested here from the QUEUE.)

## Papers

(Empty for now; prior art is queued in `sources/QUEUE.md` and ingested via `/ingest-source`.)

## Decisions (ADRs)

- [0001-build-on-crafter-not-craftax](decisions/0001-build-on-crafter-not-craftax.md) — original Crafter (PyTorch/gym, framework-agnostic) over Craftax/JAX (proposed)

## Experiments

(Empty for now; build/validation runs land here — the P1 validation gate is the first.)

## Wanted pages (linked but not yet written)

- Prior-art paper pages (CrafText, RTFM, Messenger/EMMA, SILG, LDD) — queued for ingest
  in `sources/QUEUE.md` (verify-gap-first gate).
