# Judge smoke (2026-12-18)

One cell, 20 items + 4 controls, pinned judge `google/gemma-4-12B-it` on
Modal L40S via `pipeline/evals/serve_modal.py`, client
`gate.openai_judge_fn` with the frozen gate prompt
(`configs/datagenerator/gate.yaml:64`). Proves the serve path and the
response schema; does NOT validate judge quality (see finding 1).

## Numbers

- Endpoint: `https://sanggusti--qc-native-preference-eval-vllmserver-serve.us-east.modal.run/v1`
  (deploy needed `MODAL_IMAGE_BUILDER_VERSION=2025.06`; the workspace
  default 2024.10 is rejected by modal client 1.7.0).
- Cold start to `/v1/models` 200: 361 s (4 timed-out polls, then ready).
- 20/20 calls on `sanggusti/gsm8k-id` test rows 0-19 returned valid
  `{esa_score 0-100, spans list}` JSON in 16.4 s wall (0.82 s/call).
- All 20 esa_scores were 100 with empty spans.
- Cost: 1050 s server-uptime proxy on L40S at $0.95/hr = $0.28
  (ledger job `judge-smoke-gsm8k-id`, 315th entry; total $224.46 of
  $280). Inside the $0.50 smoke cap.
- Tracking: wandb run `judge-smoke-gsm8k-id-gemma4-12B`, project
  `qc_native_preference_tuning`.

## Output sample

Row `gsm8k-test-00000` (normal id translation):

```json
{"esa_score": 100, "spans": []}
```

## Negative controls (warm server, 4 extra calls)

| Control | Judge output |
|---|---|
| `echo_untranslated` (translation = the English source itself) | `{"esa_score": 100, "spans": []}` |
| `truncated` (first 12 chars) | `{"esa_score": 0, "spans": [[0, 11]]}` |
| `numbers_changed` (16->61, tiga->tujuh) | `{"esa_score": 65, "spans": [[14, 25], [38, 45]]}` |
| `normal_row21` (sanity) | `{"esa_score": 100, "spans": []}` |

## Findings (block the full sweep, not the protocol)

1. The frozen prompt does not catch the untranslated-echo case (scores
   100). The gate's step-1 echo check (`echo_chrf_max`) already blocks
   such rows before judging, so triage ranking is unaffected, but any
   judge-labeled clean subset would inherit the blind spot. Fix needs a
   methodology amendment (the prompt is pinned), not a silent edit.
2. Judge spans come back as bare offset pairs (`[14, 25]`), not the
   `{start, end, severity, category, note}` objects
   `review_import.parse_annotation` expects (`span.get` raises on a
   list). A span-normalization shim is needed before judge/human span
   comparison.
3. Latency variance is large: the 4 control calls took 349.9 s wall
   (~87 s/call) vs 0.82 s/call in the main batch, cause unmeasured
   (no per-call timing, no retries/timeout in `gate.openai_judge_fn`).
   The full sweep must use a threaded caller with per-call timeout and
   retries (the `openai_translate_fn` pattern) and a conservative rate
   until the variance is explained.
4. Deploy friction, recorded for the sweep command: image builder
   version pin + `modal app stop -y` (bare stop prompts and aborts
   without a TTY) + dummy `OPENAI_API_KEY` for the client.

---

# 24B smoke (2026-12-20)

Same 20 items (`sanggusti/gsm8k-id` test rows 0-19, embedded
`question_en` source) + same 4 controls, judge
`mistralai/Mistral-Small-3.2-24B-Instruct-2506` with vLLM online FP8
(`--quantization fp8` via `QC_SERVE_EXTRA_ARGS`, served by
`pipeline/evals/serve_modal.py`) on one Modal L40S, same frozen gate
prompt (`configs/datagenerator/gate.yaml`), same `openai_judge_fn`
call shape plus per-call timing and a 300 s per-call timeout
(probe `/tmp/judge24_smoke.py`, results
`/tmp/judge24_smoke_results.json`). Servability evidence: Hub 200,
ungated, Apache-2.0, card-declared `id`/`ms`, `library_name: vllm`,
arch `Mistral3ForConditionalGeneration` natively supported by vLLM
(same arch as the docs-listed 3.1 example); bf16 weights (~48 GB)
cannot fit one L40S, FP8 (~24 GB + ~1.3 GB KV at 8192 ctx) fits with
headroom on the FP8-capable Ada card. Rejected alternative:
`RedHatAI/...-FP8` has no `config.json` (Mistral-native
`consolidated.safetensors` only), so vLLM cannot load it directly.

## Numbers

- Endpoint: `https://sanggusti--qc-native-preference-eval-vllmserver-serve.us-east.modal.run/v1`
- Cold start to `/v1/models` 200: 280 s (poll 4; faster than the
  12B's 361 s despite the 48 GB weight download).
- 24/24 calls returned valid `{esa_score 0-100, spans list}` JSON
  under the 12B validity rule (valid rate 1.0).
- Main-row esa_scores (rows 0-19):
  `90 80 80 95 95 90 95 80 95 95 95 95 95 90 95 95 95 90 80 90`
  (mean 90.75, population sd 5.76, range 80-95) vs 12B's twenty
  100s.
- Per-call latency (n = 24): min 0.8 s, p50 6.1 s (upper-median;
  interpolated median 6.0 s), max 15.4 s,
  total judge wall 157.2 s (mean 6.6 s/call). Main-only sorted:
  `3.1 3.1 4.4 4.5 4.7 4.8 4.9 5.9 5.9 5.9 6.1 6.3 6.8 7.4 7.6
  9.4 9.9 12.3 12.5 15.4`. No timeout, no retry, no 87 s/call
  anomaly; latency tracks output length (detailed spans cost
  seconds, empty spans return in ~1 s).
- Cost: 540 s server-uptime proxy (app 03:01-03:09 UTC, rounded up)
  on L40S at $0.95/hr = $0.14 (ledger job
  `judge-smoke-gsm8k-id-mistral24B-fp8`, 316th entry; total $224.60
  of $280). Inside the $0.50 smoke cap and the $5 task cap.
- Tracking: wandb run `judge-smoke-gsm8k-id-mistral24B-fp8`, project
  `qc_native_preference_tuning`.

## Side-by-side vs the 12B smoke

| Case | 12B (gemma-4-12B-it bf16) | 24B (Mistral-Small-3.2 FP8) |
|---|---|---|
| main rows 0-19 | all 100, empty spans | 80-95 (mean 90.8), 1-4 dict spans each |
| `echo_untranslated` | 100, `[]` | 100, `[]` (identical blind spot) |
| `truncated` | 0, `[[0, 11]]` | 0, `[{'text': 'Bebek-bebek', 'error': ...}]` |
| `numbers_changed` | 65, `[[14, 25], [38, 45]]` | 70, 3 dict spans incl. "61 instead of 16" + "tujuh (7) instead of three" + one noisy span |
| `normal_row21` | 100, `[]` | 85, 3 fluency dict spans |

Correction: the 12B controls script reads index 20 for the
`normal_row21` control (name off by one); the 24B smoke replicates
index 20 exactly, so the row above compares identical items.

## Findings (block the pin change, not the protocol)

1. The echo blind spot persists at 24B (echo scores 100). The
   Appendix A guard-sentence amendment is still required before any
   judge-labeled clean subset, regardless of pin.
2. Span schema is dict-shaped and inconsistent, not bare pairs: only
   1/24 responses (the empty one) match `[start, end]`. Observed
   shapes include `{error, start, end, details}`, `{error, span,
   explanation}`, `{text, error, severity}`, and
   `{source, translation, note}`. The section-2
   span-normalization shim must therefore be tolerant (extract
   `start`/`end` where present; text-anchored spans need
   offset recovery or a text-match secondary metric), not the
   bare-pair wrap the 12B smoke suggested.
3. Latency is explained (output length), unlike the 12B's
   unexplained 87 s/call batch: still use the threaded caller with
   per-call timeout for the sweep, but the rate is measurable.
   Sweep estimate: 1310 calls x ~6.6 s ~= 2.4 h warm + cold start
   ~= ~$2.40 at L40S rates, inside the $5 sweep cap (but above the
   $2 triage sub-cap; re-split caps if the pin changes).
4. The 24B is more discriminating on clean rows (80-95 with
   specific fluency notes vs twenty 100s), which is the desired
   direction for triage ranking; whether the extra strictness
   agrees with humans is exactly what the section-2 probe decides.
5. FP8 caveat: these numbers come from online W8A8 quantization at
   load. No bf16 reference run exists (it would need an 80 GB card;
   ~$1 on A100, not spent); span quality under quant is unverified
   against full precision.
