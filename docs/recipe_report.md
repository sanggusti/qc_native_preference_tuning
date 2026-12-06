# SFT Recipe Report: finetuning harms the 2B base on both task types

Date: 2026-12-06. Status: pilot evidence complete; no matrix finetunes launched. Every number below traces to a committed table or figure under `results/recipe/`, each with a provenance record over the 11 eval-log SHAs that produced it.

## 0. Takeaway

Supervised finetuning on 1,000 rows degrades Qwen3.5-2B everywhere it was tried, under two data formats and three dose settings. Bare-target SFT (approach B) collapses gsm8k-en to 0.10 (n=50, base 0.797) and medpool-en to 0.124/0.140 across two replicates (base 0.576, criterion bar 0.626): below chance, seed-robust, dead. Full-solution SFT (approach A) preserves chain-of-thought shape but still degrades at every tested dose: base 0.797, 1 epoch 0.682, lr5e-5 x3 0.626, 3 epochs 0.577, all intervals non-overlapping with base. Within-LR and within-epoch comparisons both show more training is worse; cross-knob dose is not a single quantity. Paired flips run 369-to-79 against finetuning on en (McNemar p = 7.3e-46) and 120-to-7 on medpool (p = 1.1e-27). The lowest train loss (0.356) pairs with bad eval: consistent with overfitting, though with no validation curve or epoch-wise evals, style-shift and instruction damage are not ruled out. No language-medium comparison is meaningful on a recipe that destroys the patient, so the matrix stays parked until the recipe question is resolved (native-style data, cooler/longer variants, or a method pivot).

## 1. What was run

Eleven eval cells, all temperature 0 per the pinned series decoding (plan threads --temperature 0.0; eval logs do not record decoding args), max-tokens 2048, served one checkpoint at a time from Modal vLLM (A10G). Bases are the pinned #63 cells; finetunes are A100 LoRA (r16/a32, batch 4, cosine) on 1,000-row train splits. Metered Modal spend for the recipe program is $4.66 (`results/recipe/cost.md`, finetunes + translation + recorded evals; full-split eval serving has no ledger row); finetune train-loss curves landed in the `huggingface` wandb project instead of this one because `train_lora` never sets `WANDB_PROJECT` (follow-up fix noted, losses below re-verified from those runs).

| Run | Train loss (final step, wandb) | Eval |
|---|---|---|
| B gsm8k-en r1 (bare target, 3ep) | 0.528 | 0.10, n=50 |
| B medpool-en r1/r2 (bare letter, 3ep) | 0.550 / 0.492 | 0.124 / 0.140, n=250 |
| A gsm8k-en r1 (solutions, 3ep) | 0.356 | 0.577, n=1319 |
| A gsm8k-id r1 (solutions, 3ep) | 0.445 | 0.552 id / 0.663 en, n=1319 |
| A gsm8k-en 1ep (deviation) | 0.698 | 0.682, n=1319 |
| A gsm8k-en lr5e-5 (deviation) | 0.601 | 0.626, n=1319 |

*Losses: last logged train/loss from the wandb finetune runs. Full accuracy table with bootstrap and Wilson intervals: `results/recipe/recipe_table.md`.*

## 2. Dose ladder (approach A, gsm8k-en)

![gsm8k-en accuracy by SFT dose](../results/recipe/dose-response.png)

*Figure 1. Accuracy falls with SFT dose on each knob; every finetuned interval sits fully below base. Blue dash: base reference.*

| Run | Accuracy | boot95 |
|---|---|---|
| base en | 0.797 | [0.775, 0.819] |
| lr5e-5 x3ep (dev) | 0.626 | [0.600, 0.651] |
| 1ep (dev) | 0.682 | [0.657, 0.707] |
| r1 3ep | 0.577 | [0.550, 0.603] |

Per-knob, harm is consistent: at the pinned LR, 3 epochs (0.577) is worse than 1 epoch (0.682); at 3 epochs, 2e-4 (0.577) is worse than 5e-5 (0.626), and the paired lr5e5-vs-r1 comparison separates them (212 to 148 flips, McNemar p = 8.7e-4, now a flips.md row) despite overlapping CIs. Gaps to base run 11.5 points (1ep), 17.1 points (lr5e5), and 22.0 points (3ep); no tested dose comes close, so the recipe direction, not just its magnitude, is suspect at this scale.

## 3. Approach (B) is dead on both task types

![medpool-en bare-target kill](../results/recipe/medpool-kill.png)

*Figure 2. Bare-letter SFT collapses medpool-en below chance on both replicates. Gray dotted: chance 0.25; blue dashed: criterion-1 bar (base + 0.05 = 0.626).*

On medpool-en the base scores 0.576 [.516, .636]; r1 scores 0.124 [.084, .168] and r2 0.140 [.100, .184] (item-bootstrap 95%; Wilson in the companion table). Criterion-1 (>= 0.626) fails by ~50 points on both replicates. The mechanism is visible in the completions: the finetuned model emits free-text medical prose, r1 hitting ANSWER: [A-D] on only 48/250 items (19.2%; r2: 57), because training never showed the choices block the eval requires. On gsm8k-en the (B) r1 scores 5/50 = 0.10 (base 0.797): bare-number completions with no reasoning, exactly what prompt->bare-target training teaches. Two task types, two mechanisms (format collapse, CoT collapse), same verdict.

## 4. Pilots by language (approach A)

![Full-solution pilots vs base](../results/recipe/pilots-by-language.png)

*Figure 3. Full-solution SFT degrades in every language tested, including English regression after id tuning.*

| Cell | Accuracy (item-bootstrap 95%) | Base reference |
|---|---|---|
| en pilot on en | 0.577 [.550, .603] | 0.797 |
| id pilot on id | 0.552 [.525, .579] | 0.669 |
| id pilot on en | 0.663 [.638, .689] | 0.797 |

The id pilot degrades its own language by 12 points and English by 13. No language is spared, so the damage is not a translation-quality artifact of one sidecar.

## 5. Mechanism: flips and format shift

![Paired flips](../results/recipe/flips.png)

*Figure 4. Every plotted base-vs-tuned comparison loses far more items than it gains; all plotted McNemar p-values are below 1e-9 (the table additionally holds the lr5e5-vs-r1 pair at p = 8.7e-4).*

![Output-convention shares](../results/recipe/format-shift.png)

*Figure 5. SFT rewrites the output convention: base models use ANSWER:, approach-A models switch almost entirely to #### (as trained), approach-B emits bare numbers, medpool r1/r2 mostly free prose.*

Two exhibits from the en pilot flips (target 18, model answers 88; target 64, model answers 120): fluent solution-shaped text with confident, wrong setups. The (B) gsm8k cell joins the flip table too (38-to-1, p = 1.5e-10, n=50). The model learned the solution surface form (First/Then steps, <<annotations>>, #### line) while its arithmetic composition got worse, the classic small-model SFT failure of form without function.

## 6. Cost

Recipe-program Modal spend is $4.66 total (`results/recipe/cost.md`): $2.58 across 12 sft entries (~$0.40-0.52 per 1,000-row A100 finetune), ~$0.15 per recorded 250-item A10G eval cell, $1.18 for the four-language solution translation (full-split eval serving has no ledger row). The dose ladder itself (the 1ep + lr5e5 deviation finetunes, the $0.1751 + $0.2653 sft rows, matched to the two -dev wandb runs by wall time) cost $0.44.

## 7. What this means and what comes next

The pinned recipe (lr 2e-4, 3 epochs, LoRA r16) cannot carry a medium comparison: every arm would measure damage, not learning. Ordered next steps: (1) native-style solutions (approach A2): restyle translated solutions into the model's own CoT voice and re-run the en/id pilots; a recovery toward base isolates style conflict as the mechanism. (2) Current-method comparison (approach C): ORPO/SimPO/GRPO/RFT survey against DPO on the low-resource languages, then the winner at the same 1k scale. (3) Floor (approach E): if neither recovers, report the negative result with this mechanism evidence. Limitations of this report: the (B) gsm8k cell is n=50 (already decisive at p ~ 0); (A) pilots are single-replicate; only en/id piloted so far; train-loss curves live in the wrong wandb project (fix pending); word-level translation swaps (ten->limo class) are invisible to the digit checker and await native-speaker spot review.
