# Dataset coverage report

Finished datasets and coverage for the S01 data phase. Updated by the agent
whenever a dataset run completes: verify rows, gate verdict and Hub repo, then
update the tables below and the ledger in `docs/experiments.md` section 3.

Last updated: 2026-12-05 (gsm8k -pro1 v2 threaded splits replace v1; admission rules 4/9 evaluated).

All splits live under the planner names `sanggusti/gsm8k-{lang}` and
`sanggusti/medpool-{lang}` (renamed Nov 30 from `math-qa-*` / `medical-qa-*`,
identical rows). English splits are built locally at zero Adaption spend:
gsm8k-en reproduces the seeded train subset (id overlap 1000/1000 with every
translation), medpool-en is the canonical-schema conversion of the source pool.
Every test split carries the canary column and gsm8k tests carry the mgsm tag
(250 items, text-matched 250/250).

Admission status is partial: structure, lid_share, chrf_floor and leakage are
evaluated (verdicts: `admission-step0.json` in `sanggusti/gsm8k-gate-reports`);
nllb_ratio, register, human_answer and human_errors are pending. No language is
fully admitted yet; bjn/bug are provisional and bug fails chrf_floor outright.

## Summary

| Set | Coverage | Rows | Status |
|---|---|---|---|
| FLORES-200 calibration | 9/9 languages (8 translated + en source) | 8,096 translated | complete |
| gsm8k train (1000 subset) | 9/9 incl. en (partial gate) | 9,000 | done |
| gsm8k test (1319) | 9/9 incl. en (partial gate) | 11,871 | done |
| gsm8k test -pro1 (threaded re-instantiation, v2) | 9/9 incl. en (233-239 solved of 1319) | 11,871 | done 2026-12-05 (v1 replaced, see incident 7) |
| medpool train (1000) | 9/9 incl. en (partial gate) | 9,000 | done |
| medpool test (250) | 9/9 incl. en (partial gate) | 2,250 | done |
| medqa | superseded by the medpool decision (tier 3, issue #62) | 0 | not translated; registry entry kept |
| NLLB back-translation (L test to en) | 8/8 languages | 10,552 | done 2026-12-05 (data/nllb) |
| gsm8k test -rt (NLLB back-translation) | 8/8 incl. fidelity column | 10,552 | done 2026-12-05 |
| NLLB second-opinion / eval-split sets | pending Modal work | 0 | not started |

## FLORES-200 calibration (complete)

Full devtest (1,012 sentences) translated with the pinned blueprint route.
On the Hub as `sanggusti/flores200-calibration-{lang}` with provenance cards.
All wandb runs backfilled (`datagen-flores-calibration-{lang}`).

| Lang | Rows | Hub repo | Adaption dataset id | Status |
|---|---|---|---|---|
| id | 1012 | [flores200-calibration-id](https://huggingface.co/datasets/sanggusti/flores200-calibration-id) | cadb6a23 | verified id |
| jv | 1012 | [flores200-calibration-jv](https://huggingface.co/datasets/sanggusti/flores200-calibration-jv) | 407e0307 | verified jv |
| su | 1012 | [flores200-calibration-su](https://huggingface.co/datasets/sanggusti/flores200-calibration-su) | 432a5c09 | verified su |
| min | 1012 | [flores200-calibration-min](https://huggingface.co/datasets/sanggusti/flores200-calibration-min) | 9ebd2033 | verified min |
| ace | 1012 | [flores200-calibration-ace](https://huggingface.co/datasets/sanggusti/flores200-calibration-ace) | bd216607 | verified ace |
| ban | 1012 | [flores200-calibration-ban](https://huggingface.co/datasets/sanggusti/flores200-calibration-ban) | 4857aa7c | verified ban |
| bjn | 1012 | [flores200-calibration-bjn](https://huggingface.co/datasets/sanggusti/flores200-calibration-bjn) | 7edd018f | verified bjn |
| bug | 1012 | [flores200-calibration-bug](https://huggingface.co/datasets/sanggusti/flores200-calibration-bug) | a12b39ae | verified bug |

Note: the server reuses display names from a small pool, so names repeat.
Dataset ids are the only reliable handle. Files: `data/calibration/`.

Translation quality vs the FLORES refs (chrF++ mean, 1012 items, recomputed
2026-12-02 from the published sets; matches admission-step0.json exactly):
id 66.6, jv 50.7, min 50.2, bjn 45.4, su 44.5, ban 40.5, ace 33.8, bug 25.0.
Floor 30 passes all but bug; own-above-Indonesian holds everywhere but bug
(id is n/a by construction). Full table: `results/baseline/flores_quality.md`.

## gsm8k translation (done)

Seeded train subset (1,000, seed 47) plus full test (1,319) per language,
pushed to Hub as `sanggusti/gsm8k-{lang}`. chrF columns are FLORES
calibration (adapt vs own ref / vs Indonesian ref); the bar is 30 absolute
and own-above-Indonesian.

| Lang | Train | Test | Hub repo | Gate | Status |
|---|---|---|---|---|---|
| en | 1000 | 1319 | [gsm8k-en](https://huggingface.co/datasets/sanggusti/gsm8k-en) | source; ids reproduce translations 1000/1000 | done |
| jv | 1000 | 1319 | [gsm8k-jv](https://huggingface.co/datasets/sanggusti/gsm8k-jv) | lid 0.94/0.94; chrf 50.7/31.4 pass | 2 leaks regenned, re-pushed |
| id | 1000 | 1319 | [gsm8k-id](https://huggingface.co/datasets/sanggusti/gsm8k-id) | lid 0.94/0.93; chrf 66.6 pass | 0 leaks; 16 regenned, 3 repaired |
| su | 1000 | 1319 | [gsm8k-su](https://huggingface.co/datasets/sanggusti/gsm8k-su) | lid 0.98/0.98; chrf 44.5/31.8 pass | 1 leak regenned, re-pushed |
| min | 1000 | 1319 | [gsm8k-min](https://huggingface.co/datasets/sanggusti/gsm8k-min) | lid 0.91/0.91; chrf 50.2/37.8 pass | 0 leaks; test rerun after timeout |
| ace | 1000 | 1319 | [gsm8k-ace](https://huggingface.co/datasets/sanggusti/gsm8k-ace) | lid 0.95/0.96; chrf 33.8/27.8 pass | 1 leak regenned, re-pushed |
| ban | 1000 | 1319 | [gsm8k-ban](https://huggingface.co/datasets/sanggusti/gsm8k-ban) | lid 0.93/0.93; chrf 40.5/30.4 pass | 1 leak regenned, re-pushed |
| bjn | 1000 | 1319 | [gsm8k-bjn](https://huggingface.co/datasets/sanggusti/gsm8k-bjn) | lid 0.67/0.68; chrf 45.4/39.6 pass, PROVISIONAL | 4 leaks regenned, re-pushed |
| bug | 1000 | 1319 | [gsm8k-bug](https://huggingface.co/datasets/sanggusti/gsm8k-bug) | lid 0.43/0.43; chrf 25.0/28.0 FAIL, PROVISIONAL | 8 leaks regenned, re-pushed |

All Hub repos hold the final clean data (17 leak-regen rows substituted
across jv/su/bjn/ace/ban/bug and re-pushed). Local `data/translated/` files
match. Gate reports in `data/gate/` are current per split.

Provisional languages (tier-2 path, user-approved 2026-11-27): bjn translator
matches human references within 8 points (0.68 vs 0.76; the 0.90 bar is
unachievable for Banjar by anyone). bug translator underperforms references
(0.35 vs 0.84; emits pure Indonesian on hard sentences) and now fails the
chrf floor (25.0 < 30) and the leakage rule (closer to Indonesian than to
Buginese). Both ship flagged; excluding bug from pooled composition until
the NLLB plus post-edit path passes is proposed in issue #105 (undecided).

## medpool translation (done)

Merged medqa (500+125) + medmcqa (500+125) pool, 1000 train + 250 test per
language, pushed to Hub as `sanggusti/medpool-{lang}`. English split is the
canonical-schema conversion of the source pool (target letter by index).
LID verdicts below compare against truncated human references per language
(see incident 6); the 0.90 bar does not transfer to fragmentary items.

| Lang | Train | Test | Hub repo | Gate | Status |
|---|---|---|---|---|---|
| en | 1000 | 250 | [medpool-en](https://huggingface.co/datasets/sanggusti/medpool-en) | source; ids align translations 1000/1000 | done |
| jv | 1000 | 250 | [medpool-jv](https://huggingface.co/datasets/sanggusti/medpool-jv) | lid 0.83/0.87 | verified, above truncated refs |
| id | 1000 | 250 | [medpool-id](https://huggingface.co/datasets/sanggusti/medpool-id) | lid 0.83/0.88 | verified, above truncated refs |
| su | 1000 | 250 | [medpool-su](https://huggingface.co/datasets/sanggusti/medpool-su) | lid 0.87/0.86 | verified, above truncated refs |
| min | 1000 | 250 | [medpool-min](https://huggingface.co/datasets/sanggusti/medpool-min) | lid 0.82/0.83 | verified, above truncated refs |
| ace | 1000 | 250 | [medpool-ace](https://huggingface.co/datasets/sanggusti/medpool-ace) | lid 0.87/0.87 | verified, above truncated refs |
| ban | 1000 | 250 | [medpool-ban](https://huggingface.co/datasets/sanggusti/medpool-ban) | lid 0.85/0.93 | 1 looped row regenned, re-pushed |
| bjn | 1000 | 250 | [medpool-bjn](https://huggingface.co/datasets/sanggusti/medpool-bjn) | lid 0.55/0.55, PROVISIONAL | 0 leaks; above truncated refs |
| bug | 1000 | 250 | [medpool-bug](https://huggingface.co/datasets/sanggusti/medpool-bug) | lid 0.20/0.20, PROVISIONAL | 9 looped rows regenned, re-pushed |

## gsm8k -pro1 splits (v2, done 2026-12-05)

Digit re-instantiation of the gsm8k test split per language, seed 47, pushed
as `sanggusti/gsm8k-{lang}-pro1` (test split, 1319 rows each). One
perturbation mapping per item derives from the English row and substitutes
structurally into every language; the target comes from re-executing the
solution's calculator-annotation chain under the mapping (threaded values
for intermediates, never independent remapping). `question_en`/`answer_en`
keep the original provenance text; `variant=pro1` and `pro1_solved` flag
perturbed rows. Local manifests:
`data/derived/gsm8k-{lang}-pro1-manifest.jsonl`. Validation: 22/22
hand-verified threaded items across chain lengths, 60/60 independent
re-thread, all passthroughs byte-identical, all solved targets fresh.

An item is perturbed only when every check passes: no cardinal number-words
(511) and no operator words (190: half/twice/double constants collide with
inputs), no percent-with-100 coincidence (9), no repetition encoding (21:
70+70 for times-two), digit-parallel translation (5-13 per language),
annotated chain that evaluates (7 without, 1 broken), chain determines the
target (33 with trailing algebra), unambiguous value threading (248-255),
no degeneracy (2-3), no sign flip (49-50), a varied literal and a fresh
target (0 collisions). The contamination DiD therefore estimates on about
240 threaded items per language (paired MDE about 8 points at q=0.2:
powered for large contamination effects only):

| Lang | Solved |
|---|---|
| en | 239 |
| id | 235 |
| jv | 237 |
| su | 237 |
| min | 236 |
| ace | 233 |
| ban | 235 |
| bjn | 235 |
| bug | 238 |

Full reason breakdown, freshness and difficulty figures: `results/pro1/`
(see incident 7 for why v1 was replaced). The `-nllb` splits still need
the eval-split NLLB set (issue #52 output).

## gsm8k -rt splits (done 2026-12-05)

English back-translations of the 8 translated gsm8k test splits
(NLLB-200 3.3B, beams 5, sentence-at-a-time, 2026-12-05), pushed as
`sanggusti/gsm8k-{lang}-rt` (test split, 1319 rows each, `variant=rt`,
`language=en`, original target kept). Raw outputs in `data/nllb/` (local
only; the pushed splits embed the back-translated text). Greedy paragraph
decoding dropped trailing sentences on 3/20 jv smoke rows; the pinned
recipe scores 0 shorts on the smoke and at full volume.

Each row carries `rt_chrf`, the chrF++ of the back-translation against the
original English. The floor is 30, calibrated by eye: everything below it
is Bible-text hallucination (NLLB falls into KJV phrasing on Acehnese and,
rarely, Buginese). Analysis filters `rt_chrf >= 30`:

| Lang | rt_chrf mean / p50 | Below 30 |
|---|---|---|
| id | 71.7 / 71.6 | 0 |
| jv | 68.9 / 68.7 | 0 |
| su | 68.9 / 68.6 | 1 |
| min | 69.0 / 69.0 | 3 |
| ace | 51.6 / 51.6 | 109 |
| ban | 64.5 / 64.3 | 1 |
| bjn | 67.1 / 66.8 | 0 |
| bug | 51.1 / 50.3 | 37 |

There is no English -rt split (nothing to back-translate; round_trip
excludes en by design).

## Gate reports

All 16 per-split reports plus the probe report: [gsm8k-gate-reports](https://huggingface.co/datasets/sanggusti/gsm8k-gate-reports)
(mirror of `data/gate/`). Step-0 admission verdicts (chrf_floor, leakage):
`admission-step0.json` in the same repo.

Per-item quality columns are not on the published rows; they join by
`source_id` (equal to the published row `id`) from the gate sidecar.
Contract, sidecar naming and column list: the gate-join contract in
`docs/reproducibility.md` section 6.

Raw AutoScientist train pairs (8 Adaption datasets) are not pushed separately:
they derive from each train split in one line via `training_pair()`.

## Probes

| Probe | Rows | Result |
|---|---|---|
| id FLORES smoke (50) | 50/50 | clean Indonesian, no poisoning |
| gsm8k jv probe (50) | 50/50 | clean after leakage fix, gate green |
| gsm8k jv mini (5) | 5/5 | clean, instruction marker kept |

## Credit spend (estimates)

No billing endpoint exists; numbers are estimate responses and unit math
(~0.011 credits/row at full-run volume). Actual balance comes from the
Adaption dashboard (1687 at start).

| Item | Estimate |
|---|---|
| 8 FLORES calibrations (1012 rows each) | ~168 |
| Probes and mini-probes | ~10 |
| Failed full attempts (marker/numeral, ~7 splits) | ~150 |
| Contaminated full batch (4 languages, discarded) | ~190 |
| Clean batch, 8 languages (regen + repair incl.) | ~400 |
| Leak regens (17 rows, 5 datasets) | ~5 |
| Total spend (dashboard: 1130 used of 1687) | ~915 estimated, ~215 unaccounted |
| Remaining headroom | ~557 |

## Incidents

1. Solution leakage (Nov 2026). Translated questions contained full worked
   solutions (length ratio 2.2x). Cause: per-column runs exposed the sibling
   column and whole-item blueprints asked for it. Fix: neutral filler column,
   translate-only blueprints (PR #89).
2. Marker pin backfire (Nov 2026). Pinning `ANSWER:` in item blueprints primed
   solutions into ~20% of jv/su questions. Fix: instruction translates on its
   own 1-row dataset with the pinned blueprint; items never mention `ANSWER:`.
3. Source typo ghost numeral. gsm8k test-00278 contains `9for Marco`, which the
   numeral check demanded in translations. Fix: letter-boundary numeral regex.
4. Display-name reuse. The server renames datasets from a small pool
   (`identity_text_pairs` used 5 times). Track by dataset id only.
5. Decoder repetition loops. The translator degenerates into syllable loops
   on some longer sentences, worst in bug (9 rows up to 49KB) and once in ban.
   Structure checks pass them (numerals survive); only the length band flags
   them. Fixed per row by regen with verification; a repetition detector swept
   all languages (questions and choices) before release.
6. LID thresholds do not transfer to fragments (converted to an amendment in
   `docs/experiments.md` section 4, #109). FLORES-calibrated bars fail human
   references truncated to 5 words, so medpool verdicts compare against
   per-language truncated-reference bars instead of the frozen 0.90 bar:
   id 0.78 (788/1012), jv 0.57 (576/1012), su 0.58 (591/1012),
   min 0.55 (556/1012), ace 0.65 (657/1012), ban 0.48 (487/1012),
   bjn 0.42 (430/1012), bug 0.53 (541/1012). Each bar is the share of
   FLORES-200 devtest references, truncated to the first 5 words, labelled
   the target code by GlotLID model_v4_small at or above the step-0
   calibrated threshold (`calibrate_lid_threshold`, 95 percent of full
   references pass); recompute with `FastTextLid` in
   `pipeline/datagenerator/gate.py`.
7. pro1 v1 targets wrong on multi-step items (Dec 2026, issue #178). The
   last-expression recomputation remapped intermediate solution values
   independently (gsm8k-test-00003: target 208 for a 650 question), collapsing
   the first base_pro1 sweep 30-53 points in every language. Fix: threaded
   annotation re-execution with chain-visible mapping, degeneracy invariance,
   sign rule, operator/percent/repetition screens (v2, 233-239 solved of
   1319). The v1 Hub splits were replaced in place and the sweep rerun; the
   v1 logs are invalid and were deleted.
8. Inspect dataset snapshot staleness (Dec 2026, issue #180). Inspect
   `hf_dataset` snapshots Hub rows to its own disk cache on first read and
   never revalidates without a revision pin, so the first v2 sweep silently
   re-evaluated the v1 snapshot (identical accuracies). Fix now: delete the
   stale snapshot dirs before sweeping republished splits; durable fix is
   per-sweep Hub SHA pins (issue #180). Baseline sweeps verified unaffected
   (1319/1319 en inputs match current Hub).

## Follow-ups

- Probe outputs overwrite full-split files (same path). Probe runs should write
  `gsm8k-{lang}-{split}-rows{N}.jsonl` instead.
- Row regen covers genuine defects; NLLB fallback and exclusion rungs need the
  Modal NLLB set first.
- medqa translation is superseded: issue #62 decided medpool (see the medpool section above).
