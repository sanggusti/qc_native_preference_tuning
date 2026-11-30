# Modal-only cost model (Adaption credits at zero)

Status: estimates with calibration gates, not measured spend. Closes #102.
Rates from `configs/modal_rates.yaml` (cap $200/mo, ledger enforced by
`pipeline/modal_runner/budget.py`). Adaption path: translation is complete;
managed finetunes are blocked at zero credits.

## sft training (the Modal path)

Per-run GPU time is unmeasured. Parametric bound for one run (1,000 rows,
4B LoRA, pinned epochs E): tokens ≈ 500k × E; A100 LoRA throughput ≈
1,000-3,000 tok/s → roughly 5-45 min → $0.20-$1.50 at $2.00/hr.
Six sft_check runs: about $2-9. Full-series Modal pivot (93 finetunes):
about $20-140, inside the cap across one to two months.

Calibration gate: the first smoke run (max_rows=50, epochs=1) measures
tokens/s; scale the bound before buying the rest.

## Evaluations

405 cells, dominated by per-cell vLLM time on A10G ($0.60/hr). At an
assumed 50-100 items/min, a 1,319-item cell takes 15-25 min ($0.15-0.25);
the sweep is then roughly $60-100. Calibration gate: the Phase 2 base
evals measure the first cells; re-bound before the sweep.

## NLLB set and judge

NLLB second-opinion plus back-translation (≈25k rows, 3.3B, batched):
under $1 on A10G. LLM judge (≈4k calls on L40S): a few dollars.

## Recipe decision (maintainer)

sft copies the pinned AutoScientist hyperparams, which are null and cannot
be pinned at zero credits. Three options in order: (a) probe whether
`recommend_hyperparams` works at zero credits (it launches nothing, may be
free); (b) wait for credits, pin once, run everything on sft with pinned
fields (keeps the S01 recipe); (c) new series file with a literature-cited
Modal-native recipe (changing a constant means a new series, per AGENTS.md).
No finetune of any kind runs before one of these is recorded.
