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
