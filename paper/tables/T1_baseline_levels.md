# T1. Untuned baseline accuracy by language and base (GSM8K)

Accuracy with Wilson 95% interval, n = 1319 per cell, full test split, locale-tolerant numeric scorer, temperature 0. Wilson shown; the item-bootstrap interval agrees to 0.001. Gate flags: floor 0.30 on Indonesian, 0.15 on Minangkabau; ceiling 0.80 on English (ceiling-risk means headroom for positive transfer is only a few points); '--' means no gate applies to that language. The ceiling rule used here is the 0.80 selection rule; the methodology also states a 0.85 labeling rule, footnoted wherever the verdict could differ. Acehnese and Buginese were parked from finetuned phases after scoring 0.090/0.137 on the finetuning primary base, below the 0.15 floor (experiments ledger 2026-12-14); contrast-base values shown for reference.

| Eval language | Primary base (Gemma 3 4B) | Primary gate | Contrast base (Llama 3.2 3B) | Contrast gate |
|---|---|---|---|---|
| English (en) | 0.892 [0.874, 0.907] | ceiling-risk | 0.812 [0.790, 0.832] | ceiling-risk |
| Indonesian (id) | 0.806 [0.784, 0.826] | clears | 0.625 [0.599, 0.651] | clears |
| Javanese (jv) | 0.556 [0.529, 0.582] | -- | 0.180 [0.160, 0.201] | -- |
| Sundanese (su) | 0.519 [0.492, 0.546] | -- | 0.213 [0.192, 0.236] | -- |
| Minangkabau (min) | 0.537 [0.510, 0.564] | clears | 0.300 [0.276, 0.326] | clears |
| Acehnese (ace) | 0.250 [0.228, 0.274] | -- | 0.154 [0.135, 0.174] | -- |
| Balinese (ban) | 0.367 [0.341, 0.393] | -- | 0.199 [0.178, 0.221] | -- |
| Banjarese (bjn) | 0.553 [0.526, 0.579] | -- | 0.373 [0.347, 0.399] | -- |
| Buginese (bug) | 0.231 [0.209, 0.254] | -- | 0.144 [0.126, 0.164] | -- |

SOURCES: results/baseline/baseline_table.md:3-11, results/baseline-contrast/baseline_table.md:3-11, results/baseline/floor.md:1-5, results/baseline-contrast/floor.md:1-5. Base ids: configs/series/s01_language_medium.yaml base_models (primary google/gemma-3-4b-it, contrast meta-llama/Llama-3.2-3B-Instruct). NOTE: finetuned phases (T2-T5, T7) use a different primary base (Qwen/Qwen3.5-2B per configs/series/s01c_language_medium.yaml); only the contrast base is shared.
