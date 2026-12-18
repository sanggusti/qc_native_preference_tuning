# T8. English-regression and native-DiD checks (PENDING, zero-GPU)

> INTERNAL - not for publication. Terms below are the study's internal labels so the gap is actionable; the paper draft must not cite them.

STATUS: not computed. The eval cells ran and exported (regression-* and native_pro1-pro1 dirs under logs/s01c_language_medium/gsm8k/; docs/experiments.md ledger), but no Reg(L) or native-DiD analysis exists in results/. Both are zero-GPU analyses of existing logs:

| Check | Definition (reader words) | Inputs |
|---|---|---|
| English regression per tuned language | English accuracy of the language-tuned checkpoint vs untuned base English | logs/s01c_language_medium/gsm8k/en/regression-{L}/ vs base |
| Tuned-checkpoint contamination check | [native-tuned English minus fresh-number English] minus [native-tuned language minus fresh-number language] on solved items | native_pro1-pro1 exports + sanggusti/gsm8k-{language}-pro1 solved flags |

SOURCES: none yet (gap). Design refs: docs/methodology.md E4/DiD sections; base-only DiD precedent results/pro1/did.md; helpers pipeline/evals/pro1_did.py, src/analysis/inference.py contamination_did. This table ships as a placeholder so the paper draft cites the gap honestly.
