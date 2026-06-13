---
name: ingest-source
description: >
  Properly ingest a paper/repo/post into the knowledge base. Use when asked to "ingest",
  "read this into the KB", "add this source", or when processing the prior art in
  knowledge/sources/QUEUE.md (the verify-gap-first pass).
---

# Ingest a source

Authoritative: `knowledge/_schema/PROCESS.md` §1. Checklist:

1. **Verify** — resolve the URL/arXiv id (WebFetch / WebSearch). Confirm title + authors
   match what we think it is; the QUEUE flags some ids as from-memory (`~`) — fix them.
   Register in `knowledge/sources/SOURCES.md` (add the row: id, title+venue, URL, verified
   date, read state, page link) and remove the item from `QUEUE.md`.
2. **Read it** — actually fetch the full text (`ar5iv.labs.arxiv.org/html/<id>`; arXiv
   `abs` pages are abstract-only). For the verify-gap-first pass you may delegate the deep
   read to the **paper-reader** agent (one per source, in parallel) and ingest its
   structured output. If only the abstract was feasible, the page stays `status: stub`,
   `read_state: abstract-only`.
3. **Write the page** from `knowledge/_schema/templates/paper.md` into `papers/`. For a
   prior-art env paper the **Gap verdict** section is mandatory (does it already fill
   rich-world + mandatory-read-to-learn-DYNAMICS + framework-agnostic?) and **What to
   steal** must be concrete.
4. **Propagate** — update affected pages (requirements links, concept pages, INDEX
   "Wanted pages") and cross-link both directions. A decisive verify-gap finding warrants
   an `experiments/` or `decisions/` page — propose it (don't silently rewrite
   `owner: human` pages).
5. **Bookkeep** — `INDEX.md` line, `LOG.md` entry (`## [date] ingest | <title>`, pages
   touched).

Authority reminders: every load-bearing claim cites a source id; this page may not cite
stubs/stale pages as authority; never silently edit `owner: human` pages (requirements,
decisions, schema) — propose.
