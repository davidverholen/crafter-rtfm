---
status: stub          # stub | draft | current  (draft requires read_state >= skimmed)
owner: crafter-rtfm
scope: shared          # prior-art field knowledge is reusable beyond this project
sources: [arxiv:XXXX.XXXXX]
verified: false        # were key claims checked against the source itself?
read_state: abstract-only   # abstract-only | skimmed | read
last_reviewed: YYYY-MM-DD
---

# <Author Year> — <Short title>

> One line: what this is and why it was queued — instruction-following vs
> read-to-learn-dynamics, and the one thing we steal.

## What it is

2–5 sentences, plain language.

## Why it matters here

Relevance to crafter-rtfm (a read-to-learn-dynamics grounding benchmark on Crafter).

## Gap verdict (verify-gap-first — mandatory for prior-art env papers)

Rate each axis with evidence (section/figure refs):

- Rich pixel / Crafter-class world? — yes / no / partial
- Mandatory **read-to-learn-DYNAMICS** (text = the *rules* of this episode, not a
  *goal* to follow; reading is required, not optional)? — yes / no / partial
- Framework-agnostic (usable outside its native JAX/torch)? — yes / no
- **Does this env ALREADY fill our gap (all three)?** If yes → we reuse/port and stop.

## What to steal

Concrete: task taxonomy, randomization / referent-swap protocol, baselines
(EMMA attention, txt2π, LDD, …), metrics — each with a ref.

## Details

Method, env, baselines, results. Every load-bearing claim cites the source id.

## Open questions

What we couldn't confirm; feeds the ingest/experiment queue.

## Links

[[requirements]] ·
