# Knowledge Base Log

Append-only. Entry format: `## [YYYY-MM-DD] <ingest|query|lint|curation> | <title>`

## [2026-06-14] curation | repo bootstrapped

Scaffold + requirements + knowledge base for **crafter-rtfm** created. The
context-architecture KB was re-instantiated from the world-model sibling project
(Karpathy LLM Wiki structure × Context Architecture operating model): `_schema/`
(SCHEMA + PROCESS + 3 templates), `INDEX`, this `LOG`, `sources/QUEUE`, `decisions/`,
`design/`, and empty `concepts/` + `experiments/` placeholders.

Requirements seeded from the authoring world-model project's grounding-env spec into
`design/requirements.md` (the canonical source of truth): a read-to-learn-dynamics
grounding benchmark on Crafter — mandatory-reading mechanisms (R1 randomized recipes /
R2 referent-swap / R3 hidden dynamics), faithful manual generation, the verification
harness (correct/none/swapped/shuffled + reading-necessity & grounding metrics, the
differentiator), the gym `Dict{image,manual}` interface, baselines (no-text RL, EMMA,
LDD, oracle), and the phased build with the **P1 validation gate** (no-text RL must fail,
oracle must solve).

Seed ADR 0001 (proposed): build on the original Crafter (PyTorch/gym, framework-agnostic)
over Craftax/JAX, since CrafText is JAX and the env core must stay DL-framework-free.

Prior art queued (verify-gap-first gate, before any env code): CrafText, RTFM,
Messenger/EMMA, SILG, Language Dynamics Distillation. Key distinction recorded in the
QUEUE: instruction-following (text = goal) vs reading-to-learn-dynamics (text = rules,
OUR target). Env not yet implemented — this is SPEC/scaffold stage.

## [2026-06-14] curation | goal sharpened (tutorial-gated hidden achievements) + license corrected

The maintainer reiterated the core goal: extend Crafter with ADDITIONAL achievements that are
hidden from pure exploration but unlockable ONLY by reading a per-episode tutorial -> tutorial
points are a direct, unfakeable grounding signal. Added as the HEADLINE mechanism R0 in
requirements.md (with the critical per-episode-randomization rule: triggers must vary each
episode or the agent memorizes once and stops reading); led the Purpose, README, and CLAUDE
mission with it. LICENSE corrected to a legally-clean dual-copyright MIT: retains Crafter (c)
2021 Danijar Hafner (MIT requires it for derivatives) + adds (c) 2026 the crafter-rtfm
author for crafter-rtfm. Crafter verified MIT from the installed package.

## [2026-06-14] curation | milestone: Phase-0 build tooling

Built this project's own skills + subagents (`.claude/`) before any env code, tailored to
a benchmark-env *build* project (adapted from the world-model sibling's research-training
tooling). Skills: `/milestone` (verify → curate → commit), `/ingest-source`, `/kb-lint`,
`/run-experiment`, and the project-specific `/validate-gate` (runs the mandatory-reading
ablation — no-text RL must FAIL, oracle must SOLVE — and refuses to report PASS otherwise,
encoding the §7 hard gate as procedure). Subagents: `code-reviewer` (Opus; hunts the
benchmark-specific failure modes — env-content leakage, broken determinism, harness/metric/
gate integrity, framework-agnostic core), `curator` (Sonnet; KB bookkeeping), `paper-reader`
(Sonnet; deep-reads one queued paper → gap verdict + page draft, for fanning out the
verify-gap-first pass). Model-delegation convention recorded in CLAUDE.md.

Supports added: `scripts/publish_check.sh` — a depersonalization gate wired into
`/milestone`-verify (no personal email / home path / hostname / name-outside-LICENSE in
tracked files); the missing `_schema/templates/paper.md` (with a mandatory gap-verdict
section) and `sources/SOURCES.md` registry, both referenced by the ingest flow.

The publish gate immediately caught pre-existing leaks from the bootstrap commit:
sanitized absolute home paths in `docs/kickoff-prompt.md` and a personal name in this
LOG (→ "the crafter-rtfm author"; LICENSE retains it as the MIT carve-out). Verify clean:
ruff passes, publish_check OK, no tests yet (env unbuilt — expected).

Next: Phase 1 — the verify-gap-first literature pass (ingest CrafText, RTFM,
Messenger/EMMA, SILG, LDD via `/ingest-source` + `paper-reader`), then record the gap
finding before any env code.

## [2026-06-14] ingest | verify-gap-first prior-art pass (CrafText, RTFM, Messenger/EMMA, SILG, LDD)

Phase 1 hard gate cleared. Deep-read all five queued sources in full (ar5iv + official
repos), one parallel reader agent each, every arXiv id verified at read time. (Note: the
custom `paper-reader`/`curator` subagents authored last milestone aren't registered until
next session, so this used `general-purpose` agents with the paper-reader contract inlined,
and the bookkeeping was done in the main loop.)

Pages written (all `status: current`, `verified: true`, `read_state: read`):
`papers/craftext-2025`, `papers/rtfm-zhong-2020`, `papers/messenger-emma-hanjie-2021`,
`papers/silg-zhong-2021`, `papers/ldd-zhong-2022`; concept `read-to-learn-dynamics` (the
core distinction + the four mechanisms that make reading provably mandatory). SOURCES.md
registered all five (verified 2026-06-14); QUEUE.md gate marked CLEARED; INDEX updated
(papers, concept, experiment; Wanted-pages cleared).

**Finding (experiment `0001-verify-gap`, the decisive record): gate PASSES — the gap is
real, no reuse/port-and-stop.** No env fills rich-world + mandatory-read-to-learn-DYNAMICS
+ framework-agnostic at once: where text = rules (RTFM, Messenger) the world is a small
symbolic grid; where the world is rich (CrafText/Craftax, ALFWorld, Touchdown) text = a
goal (and SILG further symbolizes everything). SILG's authors name "a visually rich
multi-environment grounding benchmark" as future work — crafter-rtfm's mandate. Designs/
baselines stolen and recorded: per-episode randomization + train/eval referent disjointness
+ co-occurrence neutrality (R1/R2); RTFM Rock-Paper-Scissors minimal unit; EMMA + LDD +
oracle + no-text as the baseline set (Messenger anchors: oracle ≈96%, no-grounding floor
≈0–2%). `0001-verify-gap` is `owner: human`/`draft` pending the maintainer's review.

Next: P0 — wrap Crafter as a gym `Dict{image, manual}` env with a dummy manual, end to end.

## [2026-06-14] curation | milestone: P0 — Crafter wrapped as a gym Dict{image,manual} env

First env code. `src/crafter_rtfm/`: `manual.py` (`Manual(text, facts)` + `ManualSource`
protocol + `DummyManualSource`), `env.py` (`CrafterRTFMEnv` + `ManualMode` enum),
`__init__.py` (registers `CrafterRTFM-P0-v0`). `tests/test_p0_env.py` — 10 tests incl.
gymnasium `check_env`; all green, ruff clean.

Code-review (inlined code-reviewer contract on a general-purpose agent, since the custom
subagent isn't registered until next session) caught one **blocker**: the wrapper hardcoded
Crafter's base seed to 0, so *unseeded* resets replayed one frozen world/manual tape across
processes — biasing any eval that gathers episodes without an explicit per-episode seed.
Fixed: pass `seed=None` at construction (Crafter draws a random base seed, matching vanilla
Crafter); added `test_unseeded_envs_sample_independently`. Reviewer confirmed (traced to
source) the leakage plumbing, seed-pinning reproducibility, and terminated/truncated
recovery are correct.

Knowledge: new `design/env-architecture.md` records the three load-bearing invariants P1+
must respect — (1) the leakage boundary (`facts` only in `info`, never in obs; the rendered
text is the sole rule channel the harness ablates), (2) single-entropy-source determinism
(manual rng from Crafter's own (seed, episode), not `self.np_random`), (3) the gym contract
(discount→terminated/truncated, `Text(min_length=0)`). INDEX + CLAUDE layout updated.

Next: P1 — R1 randomized recipes + templated manual + the harness (correct/none/swapped),
then the critical validation gate (`/validate-gate`): no-text RL must FAIL, oracle must
SOLVE. Pre-register the gate thresholds before building.

## [2026-06-14] curation | milestone: P1 — R0 ritual achievements + harness PASS the mandatory-reading gate

The critical build milestone (requirements §7 P1). Implemented R0 tutorial-gated hidden
achievements ("rituals") + the full verification harness + scripted baselines, and cleared
the pre-registered validation gate (experiment 0002).

Code (`src/crafter_rtfm/`):
  - `rituals.py` — R0 mechanism: K fixed-name achievements with per-episode RANDOMIZED
    action-sequence triggers; `RitualManualSource` (templated, paraphrase-varied, facts kept
    alongside text), `newly_completed` (suffix detection vs TRUE facts), `parse_manual`
    (text→triggers), `shuffle_rituals` (derangement).
  - `env.py` — all four `ManualMode`s (correct/none/swapped/shuffled); mode changes ONLY the
    displayed text, the TRUE rules always score → a wrong manual earns 0. Ritual detection +
    tutorial score in `info` (facts never in obs).
  - `harness.py` — first-class grounding API (`grounding_report`/`evaluate`/`run_episode`),
    metrics reading-necessity & grounding, scripted baselines OraclePolicy / ManualReaderPolicy
    / NoTextPolicy (bound best-case → stronger than one RL run). Torch-free.
  - registered `CrafterRTFM-R0-v0`; `tests/test_r0_rituals.py` (10 tests incl. the gate).

GATE RESULT (N=20 held-out seeds, K=3, L=4): oracle(correct)=1.00, reader(correct)=1.00,
no-text=0.00, reader(none)=0.00, reader(swapped)=0.00 → reading-necessity = grounding = 1.00.
**All six pre-registered thresholds met — PASS.** Independent review traced the separation
across 300 seeds (15× N): earned through three distinct info channels, zero leakage, zero
accidental swapped/no-text successes over 900 ritual slots. Verdict SHIP; two nits folded in
(str-cast trigger tokens; documented the equal-length detection precondition). Gate runs on a
small world (area 16×16) since R0 is world-size-independent — keeps the CI assertion ~7s.

Knowledge: experiment `0002` Result+Lesson filled (the durable gate record); `env-architecture`
updated (module map, built-so-far, extension points); INDEX + CLAUDE updated.

DESIGN CHOICE flagged for the maintainer: R0 triggers are pure action sequences
(world-independent) — the cheapest vehicle to stand up the harness + gate. They do NOT yet
exercise Crafter's rich world; world-conditioned triggers are the immediate next enrichment
(where the "rich-world" half of the gap-claim is earned). Harness/metrics/baselines carry over
unchanged.

Next: R0 world-conditioned triggers (rich-world enrichment), then R1 randomized recipes.

## [2026-06-14] curation | milestone: R0 world-conditioned + env-staged gate (rich-world enrichment)

Per the maintainer's steer (recorded in 0003): enriched R0 so triggers are WORLD-CONDITIONED
— a randomized gesture performed while a randomized {facing, time} Crafter condition holds —
and proved the mandatory-reading property in the rich-world setting via an ENV-STAGED gate
(env arranges the precondition identically for oracle + no-text; only manual access differs;
no scripted Crafter player).

Code:
  - `world_rituals.py` (new) — WorldRitualManualSource, precondition-at-first-action detection
    (newly_completed over (action, context) history), snapshot/satisfies/stage reading &
    arranging Crafter state, parse_manual, shuffle.
  - `env.py` — (action, pre-context) history; detection dispatch by facts["mechanism"];
    `stage_context` reset option; SHUFFLED dispatched to the right shuffler.
  - `harness.py` — `_gestures` schema normalizer (OraclePolicy handles both), `make_world_env`,
    `world_grounding_report` (staged). Registered `CrafterRTFM-R0World-v0` (unstaged real task).
  - `tests/test_r0_world.py` — 8 tests incl. the staged gate + a staging-required test.

GATE RESULT (0003, N=20, K=1, L=3, staged): oracle=1.00, reader(correct)=1.00,
no-text=none=swapped=0.00 → reading-necessity = grounding = 1.00. PASS.

Review (verdict SHIP-after-importants; no blockers) traced one seed end-to-end and confirmed
the separation is earned, then surfaced two corrections now folded in:
  1. The no-text floor rests on GESTURE ENTROPY, not window-limiting — under staging a
     persistent condition (static tile, daytime) can hold every step. Docs/experiment fixed;
     L documented as the floor guarantee.
  2. Spawn-context LEAK — the player spawns facing grass by day, so a {grass, day} requirement
     would be trivially true at spawn, leaking unstaged episodes. Excluded `grass` from the
     facing vocab; `test_staging_is_required` now asserts this structurally and that the
     unstaged oracle scores exactly 0.0.

Knowledge: 0003 Result+Lesson filled; env-architecture, INDEX, CLAUDE updated. Full suite 28
tests green, ruff clean, publish OK.

Next (open for the maintainer): rich-world solvability of the UNSTAGED world task via a learned
manual-conditioned baseline (EMMA-style) vs no-text — or move to R1 randomized recipes. Both
were flagged as a fork; the staged-gate pattern + harness carry over.

## [2026-06-14] curation | milestone: lock strategic direction — R1 next, baselines quarantined, unstaged task is the headline

The consumer (world-model) maintainer relayed direction; captured as durable spec/decisions
(not just advice). Key frame: today's world-model results confirmed Crafter's depth wall is
exploration/credit-bound (even SOTA can't explore to the deep tree) — the strongest motivation
for crafter-rtfm (reading the recipe is a different route to depth than discovering it). But
the consumer is mid-rung-3 on plain Crafter (~2.61%); read-to-learn-dynamics is rung-4+, so
crafter-rtfm builds to "scientifically complete + self-validated", then PAUSES rather than
over-building ahead of a consumer whose real requirements haven't crystallized.

Decisions recorded:
  - ADR 0002 (accepted): learned baselines are an optional torch-isolated extra
    (`crafter-rtfm[baselines]`), never in core/core-CI; ship a thin learnable stub, the serious
    EMMA/LDD run is the consumer's. ADR 0001 (framework-agnostic core) holds.
  - ADR 0003 (accepted): grounding (swapped) is a first-class reported metric (rules out the
    "agent just can't act" confound); the UNSTAGED navigate-to-condition task is the rich-world
    headline — staging is a gate-only device, must not stand in for the rich-world claim. R2
    referent-swap pairs with the learned stub (swap only bites on a learner).
  - design/roadmap.md: the sequencing + priority order (R1 → quarantined stub → pause).
  - requirements.md: binding amendment to §5 referencing the ADRs + build order (applied per
    the maintainer's relayed steer; requirements is owner:human).

INDEX updated (2 ADRs, roadmap). No code change this milestone — direction lock only.

Next: build R1 — randomized recipes (per-episode scrambled crafting graph; manual states the
recipes; memorization structurally impossible). Reuses staging + harness; no new deps.

## [2026-06-14] curation | milestone: R1 randomized recipes — the canonical read-to-learn-dynamics gate PASSES

Built R1 (requirements §3.2 R1, roadmap #1): per-episode scrambled crafting recipes stated only
in the manual → memorization structurally impossible. A recipe = required input multiset (held
resources, counts) + a randomized ordered craft-action procedure. The world-conditioned pattern
generalized cleanly: inventory-count precondition + craft gesture, reusing detection/staging/
harness. Env mechanism dispatch refactored into a `_CTX_MECHANISMS` registry (world + recipes
share snapshot/detect/stage/shuffle; rituals stays the action-only special case).

Code: `recipes.py` (new); `env.py` registry refactor; `harness.py` unified `_read_plan` parser
(keeps only real action tokens, so recipe input resources don't pollute the procedure) +
`make_recipe_env`/`recipe_grounding_report`; registered `CrafterRTFM-R1-v0`;
`tests/test_r1_recipes.py` (8 tests incl. the gate + staging-required).

GATE RESULT (0004, N=20, K=1, L=3, staged): oracle=1.00, reader(correct)=1.00,
no-text=none=swapped=0.00 → reading-necessity = grounding = 1.00. PASS.

Design finding (recorded): a staged INVENTORY precondition persists every step (unlike the
world mechanism's faced tile, which a move breaks), so the no-text agent gets ~N_steps windows
→ recipes need a longer procedure. L=2 measured no-text=0.05 (on the threshold); L=3 → 0.00
(~5x margin). Review (verdict SHIP, no blockers/importants) stress-tested the floor across 4
held-out seed slices + 12 guess seeds (all 0.00) and verified Crafter starts with 0 of every
input resource (so the unstaged-oracle=0 test is structurally sound). Two doc/hygiene nits
folded in (parse_manual filters procedure to craft actions matching the reader's invariant;
corrected "9 craft actions" → 10, floor governed by the 17-action guess space).

Knowledge: 0004 Result+Lesson filled; env-architecture, roadmap (R1 ✅), INDEX, CLAUDE updated.
Full suite 36 tests green, ruff clean, publish OK.

Next (per roadmap): quarantined learnable stub (crafter-rtfm[baselines], torch-isolated) — where
the swapped/grounding metric finally bites on a learner — then PAUSE for the consumer.

## [2026-06-14] curation | milestone: learnable stub — grounding bites on a LEARNER (env self-validated)

Built the quarantined learnable stub (ADR 0004 / experiment 0005) — the validation that makes
the grounding metric non-vacuous. The scripted `grounding=1.00` was tautological (the script
executes whatever it parses); a *learner* showing it is real evidence. A thin torch-isolated
pointer reader reads ONLY the manual text, attends to the t-th action mention, copies its
action; trained by behaviour-cloning the oracle from text (facts withheld) on train-disjoint
seeds. On held-out seeds of the staged R1 gate: correct=1.00, none=0.00, swapped=0.00,
grounding=1.00, **swap-follow=1.00** (under a swapped manual it performs the SWAPPED procedure).

Code: `baselines/` subpackage (text_reader.py: Tokenizer, PointerReader, train_reader,
LearnedReaderPolicy) — optional `[baselines]` extra (torch>=2, CPU); `env.py` exposes
`info["displayed_facts"]` (the shown manual's facts) for swap-follow analysis (never in obs);
`harness.py` `swap_follow_rate`; `tests/test_baselines.py` (importorskip torch) +
`tests/test_core_quarantine.py` (asserts no DL import in core). pyproject `[baselines]` extra.

Review (effectively SHIP) verified the result is EARNED, not leaked/trivial: train/eval seeds
disjoint AND produce different recipes (env `[seed,0]` vs training `[seed,1]`); learner reads
text only; with epochs=0 the architectural prior alone scores 0.15 (so reading is *learned*);
traced held-out seed 105 — under swapped the learner emits the swapped procedure, not the true
one; stable across runs + 3 eval slices. Folded in: hardened the quarantine guard to also catch
`from torch import` (was `import torch`-only); corrected a misleading rng comment; filled 0005
Result/Lesson.

Core CI posture intact: core-only run (baselines deselected) = 38 passed with no torch import in
core. Full suite 39 passed, ruff clean, publish OK.

**BUILD PAUSE REACHED** (roadmap): the env is scientifically complete + self-validated —
verify-gap → 3 scripted mandatory-reading gates → the learned swap-following proof. Deferred to
the consumer (world-model) surfacing concrete needs: serious EMMA/LDD learned eval, R2
referent-swap-on-a-learner, R3, paraphrase/curriculum/vocab breadth, packaging polish.

## [2026-06-14] curation | milestone: rung-4 env-API surface (HO-0005) — held-out splits + four-mode eval API

Consumed handoff HO-0005@commons: the world-model rung-4 manual-conditioned agent needs a
documented env-API surface. Mapped its six items to concrete API (knowledge/design/rung4-env-api.md):
items 1 (raw manual text in obs, fixed per episode), 2 (privileged `manual_facts`/`displayed_facts`
in info, never obs), 3 (four-mode harness — `ManualMode` + make_*_env + run_episode/grounding_report/
swap_follow_rate), 6 (seed reproducibility) already existed — confirmed with tests + pointers.

New (item 4): `splits.py` — content-disjoint train/test splits over held-out manuals.
`split_seeds(mechanism, "train"|"eval", n)` buckets episodes by a hash of their RULE CONTENT, so
train/eval configs are disjoint BY CONSTRUCTION (stronger than disjoint seed ranges, which only
avoid collisions probabilistically). `config_at(seed)` matches the env's per-episode rng
(`default_rng([seed, 1])`); `config_space_estimate` reports the space (R1 ≈ 1972 distinct in 2000
seeds → ≫ any training set). `tests/test_rung4_api.py` asserts content-disjointness, the obs/info
contract, reproducibility, and the acceptance smoke (an episode in each of the four modes against
the split). Exported the split API + swap_follow_rate.

Item 5 (no-text-provably-fails per mechanism): R0World ([[0003-r0-world-conditioned-staged-gate]])
and R1 ([[0004-r1-randomized-recipes-staged-gate]]) gates pointer-documented; **R2 referent-swap is
NOT built** (deferred, roadmap) — flagged in the doc + handback as out of scope for this handoff
(needs a separate requirement handoff if rung-4 wants R2).

Also corrected a factual error introduced in the stub milestone: the env draws the rule from
`default_rng([seed, 1])` (NOT `[seed, 0]`); the stub's train/eval disjointness was by seed-RANGE,
not a salt. Fixed the text_reader comment + the 0005 Result note; the rigorous content-disjoint
split now lives in splits.py.

Verify: ruff clean; `uv run pytest` = 43 passed + 1 skipped (test_baselines correctly skipped — the
default env has no torch, the quarantine working); `uv run --extra baselines pytest` runs the
learner test (1 passed). publish OK. (splits.py is a small deterministic helper with disjointness
asserted in tests — judged trivial enough to skip a subagent review.)

Next: hand HO-0005 back to world-model (answered) for their smoke + acceptance.

## [2026-06-14] curation | milestone: one_shot closes the within-episode search leak (HO-0006, vision reading-necessity)

Consumed handoff HO-0006@commons: world-model's vision+text rung-4 agent solves r1 length-1
WITHOUT reading (swapped≈correct, swap_follow≈0). Diagnosed the leak precisely (refining their
"staging leaks visually"): the dominant channel is **within-episode SEARCH**, not static vision —
an ADAPTIVE no-text agent (harness.SearchPolicy, cycles craft actions) scores 0.70 at length-1
with manual=NONE, brute-forcing the trigger from the within-episode reward (staged precondition
persists + unlimited attempts + 10-action space). The scripted NoTextPolicy is non-adaptive, so
the prior gate missed it. length-3 search = 0.00 (not searchable); static gesture-from-inputs
predictability = 0.143 ≈ chance (0.10) — static vision is a minor leak.

Fix (HO-0006 delegated the how): `CrafterRTFMEnv(one_shot=True)` — the tutorial opportunity is
forfeit after the first gesture-length window of actions, so the agent gets ONE attempt and
reading is the only way to act correctly. Verified (experiment 0006, tests/test_r1_vision_safe.py):
under one_shot length-2, SearchPolicy(none)=0.00 and NoTextPolicy(none)=0.00 (down from 0.70),
while oracle/reader(correct)=1.00 and swap_follow=1.00 — reading stays necessary AND sufficient.

Code: env.py `one_shot` option (lock after first gesture-length window); harness.py `SearchPolicy`
(adaptive no-text baseline — the stronger floor that exposes search leaks); exported SearchPolicy;
make_recipe_env passes one_shot through. Docs: experiment 0006, rung4-env-api (one_shot is the
recommended config for vision/RL consumers), INDEX, CLAUDE.

Generalizable lesson recorded: a staged controlled-A/B gate must test an ADAPTIVE no-text baseline,
not just a fixed one — staging that hands the precondition + unlimited attempts is search-
exploitable for short triggers.

Verify: ruff clean; uv run pytest = 47 passed + 1 skipped (baselines, no torch); publish OK.

Next: hand HO-0006 back to world-model (answered) — they re-run their agent under one_shot to
confirm the gate now bites for vision+text.

## [2026-06-14] curation | milestone: reading-gated dense shaping for ignition (HO-0007)

Consumed handoff HO-0007@commons (the follow-up crafter-rtfm pre-flagged on HO-0006): one_shot made
reading mandatory but the reward too sparse for a from-scratch learner to ignite. Built
`CrafterRTFMEnv(reading_shaping_coef=c)` — a dense per-step reward for advancing through the
DISPLAYED manual's gesture. Reading-gated (the gesture is ⊥ vision/world per exp 0006, so only
reading climbs it), separate from the achievement (still one_shot vs TRUE facts → search-proof, no
eval inflation), and annealable (public attr; eval uses 0). `info["reading_shaping"]` breaks it out.

Verified (experiment 0007, tests/test_r1_reading_shaping.py): a reading-follower gets 20.0
shaping/episode vs a cycler 1.0 (chance) vs no-text 0.0 — a 20× reader/search gradient (the
load-bearing property 2); SearchPolicy under shaping+one_shot still earns the achievement 0.00 (no
leak reopened); coef=0 → zero shaping and the achievement is unchanged (honest eval); reproducible.

The env delivers the dense reading-correlated gradient + property proofs; IGNITION itself (RL reward
climbs + swap_follow rises on honest eval) is world-model's acceptance — they train under
reading_shaping_coef annealed→0 and guard the reject case (correct climbs but swap_follow≈0).

Code: env.py `reading_shaping_coef` (+ `_reading_shaping`, `_gesture_of`, `info["reading_shaping"]`);
make_recipe_env passes it through. Docs: experiment 0007, rung4-env-api (training-time shaping
section), INDEX, CLAUDE. Verify: ruff clean; uv run pytest = 51 passed + 1 skipped (baselines, no
torch); publish OK.

Next: hand HO-0007 back to world-model (answered) — they confirm ignition + reading on their agent.
