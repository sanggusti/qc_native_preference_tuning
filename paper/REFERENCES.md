# Paper bibliography (harvested, verified in-repo)

Every arXiv id below was grepped in this repo; the pointer says where.
"Standard" marks textbook refs the survey assumes without citing:
re-verify before submitting. The survey notes under `docs/research/`
carry 100+ further refs with their own reference lists; this file is
the paper-useful core, grouped by what each citation supports.

## Benchmarks and datasets (the study runs on these)

- Cobbe et al., 2021. Training Verifiers to Solve Math Word Problems
  (GSM8K). https://arxiv.org/abs/2110.14168 — primary benchmark;
  `docs/baseline_report.md:147`.
- Shi et al., 2022. Language Models are Multilingual Chain-of-Thought
  Reasoners (MGSM). ICLR 2023. https://arxiv.org/abs/2210.03057 —
  anchor-hypothesis origin; `docs/research/1_intro_problem_statements.md:104`.
- NLLB Team, 2022. No Language Left Behind (FLORES-200, NLLB-200).
  https://arxiv.org/abs/2207.04672 — human anchor + second translator;
  `docs/research/4_datasets_evaluation.md:142`.
- Winata et al., 2022. NusaX (1,000 parallel sentences per language).
  https://arxiv.org/abs/2205.15960 — calibration references;
  `docs/research/5_language_as_medium.md:124`.
- Cahyawijaya et al., 2023. NusaWrites. IJCNLP-AACL 2023.
  https://arxiv.org/abs/2309.10661 — lexicon overlap framing;
  `docs/research/5_language_as_medium.md:234`.
- Belebele (900 items per language). https://arxiv.org/abs/2308.16884 —
  zero-shot exposure probe; `docs/research/5_language_as_medium.md:124`.
- M3Exam (Javanese). https://arxiv.org/abs/2306.05179 — coverage survey;
  `docs/research/5_language_as_medium.md:124`.
- IndoMMLU (14,906 questions). https://arxiv.org/abs/2310.04928 —
  Indonesian coverage; `docs/research/5_language_as_medium.md:124`.
- COPAL-ID (commonsense). https://arxiv.org/abs/2311.01012 —
  `docs/research/5_language_as_medium.md:124`.
- IndoCulture. https://arxiv.org/abs/2404.01854 —
  `docs/research/5_language_as_medium.md:124`.
- MATH-IDN (500 items, Javanese/Sundanese/Buginese; Findings of EACL
  2026, no arXiv in notes) — the only native math set for regional
  languages; `docs/research/5_language_as_medium.md:92`.
- MedQA (`bigbio/med_qa`) and MedMCQA (`openlifescienceai/medmcqa`,
  Apache-2.0): medpool sources by Hub id; paper refs not in survey —
  verify (Jin et al. 2021; Pal et al. 2022). See `docs/benchmarks.md:69`.
- Global MMLU (inclusion rule: >= 50 human-verified samples/language).
  https://arxiv.org/abs/2412.03304 — human-review bar;
  `docs/research/5_language_as_medium.md:130`.
- MMLU-ProX (parallel MMLU-Pro). https://arxiv.org/abs/2503.10497 —
  benchmark survey; `docs/research/4_datasets_evaluation.md:50`.
- MGSM-Pro (digit fragility). https://arxiv.org/abs/2601.21225 —
  pro1 motivation; `docs/baseline_report.md:154`.

## Training and preference methods (the study runs these)

- Yuan et al., 2023. RFT (sample k chains, keep correct).
  https://arxiv.org/abs/2308.01825 — the trace-mining method;
  `docs/research/9_preference_methods.md:85`.
- Rafailov et al., 2023. Direct Preference Optimization.
  https://arxiv.org/abs/2305.18290 — STANDARD, re-verify; assumed by
  `docs/research/9_preference_methods.md` (variants surveyed, original
  uncited).
- Ethayarajh et al., 2024. KTO. ICML 2024.
  https://arxiv.org/abs/2402.01306 — method arm;
  `docs/research/9_preference_methods.md:22`.
- Pal et al., 2024. DPOP (the DPO-on-math fix).
  https://arxiv.org/abs/2402.13228 — sigmoid/discopop basis;
  `docs/research/9_preference_methods.md:37`.
- Meng et al., 2024. SimPO. NeurIPS 2024.
  https://arxiv.org/abs/2405.14734 — length-debiasing context;
  `docs/research/9_preference_methods.md:15`.
- Hong et al., 2024. ORPO. EMNLP 2024.
  https://arxiv.org/abs/2403.07691 — offline baseline context;
  `docs/research/9_preference_methods.md:9`.
- Shao et al., 2024. GRPO. https://arxiv.org/abs/2402.03300 —
  parked online arm; `docs/research/9_preference_methods.md:60`.
- Dang et al., 2024. Multilingual DPO (Cohere/Aya). EMNLP 2024.
  https://arxiv.org/abs/2407.02552 — multilingual preference context;
  `docs/research/9_preference_methods.md:133`.
- Qwen3 recipe (cold-start SFT, hard filtering).
  https://arxiv.org/abs/2505.09388 — recipe anchor;
  `docs/research/9_preference_methods.md:77`.
- Hu et al., 2021. LoRA. https://arxiv.org/abs/2106.09685 — STANDARD,
  re-verify; the sft backend mechanism (r16), assumed uncited.
- She et al., 2024. MAPO (consistency-as-preference). ACL 2024.
  https://arxiv.org/abs/2401.06838 — rival prescription;
  `docs/research/3_contexts_methodologies.md:127`.

## Rival prescriptions and framing (intro/related work)

- Zhu et al., 2024. QAlign (align-then-reason-in-English beats
  translate-train 11-16 pts). ACL 2024 Findings.
  https://arxiv.org/abs/2401.07817 — closest rival;
  `docs/research/3_contexts_methodologies.md:121`.
- Chen et al., 2023. MathOctopus (multilingual tuning beats
  monolingual). https://arxiv.org/abs/2310.20246 — pooled prediction
  (H3); `docs/research/3_contexts_methodologies.md:126`.
- Zhang et al., 2023. PLUG (pivot-language instruction tuning).
  https://arxiv.org/abs/2311.08711 — pivot precedent;
  `docs/research/3_contexts_methodologies.md:120`.
- Layer-swap controlled native-vs-pivot study (native penalty only
  ~2.7-3.5 pts, removable by mid-layer swap).
  https://arxiv.org/abs/2605.26735 — language-agnostic core;
  `docs/research/5_language_as_medium.md:167`.
- Mind the Cap (output caps swing native-vs-English gaps).
  https://arxiv.org/abs/2608.04160 — cap pinning;
  `docs/research/5_language_as_medium.md:171`.
- Huang et al., 2023. XLT prompting. EMNLP 2023 Findings.
  https://arxiv.org/abs/2305.07004 — inference-time anchor;
  `docs/research/3_contexts_methodologies.md:123`.
- Cahyawijaya et al., 2024. Cendol (Indonesian-regional IT;
  LoRA-insufficient warning). ACL 2024.
  https://arxiv.org/abs/2404.06138 — LoRA limitation;
  `docs/research/5_language_as_medium.md:215`.
- Wendler et al., 2024. Do Llamas Work in English? ACL 2024.
  https://arxiv.org/abs/2402.10588 — latent-English internals;
  `docs/research/2_preliminaries_fundamentals.md:37`.
- Dumas et al., 2025. Do Multilingual LLMs Think in English?
  https://arxiv.org/abs/2502.15603 — steering follow-up;
  `docs/research/2_preliminaries_fundamentals.md:53`.
- Zhao et al., 2024. MWork/PLND (language-specific neurons).
  NeurIPS 2024. https://arxiv.org/abs/2402.18815 —
  `docs/research/2_preliminaries_fundamentals.md:57`.

## Contamination, translation quality, exposure (threats/covariates)

- Zhang et al., 2024. GSM1k. NeurIPS 2024.
  https://arxiv.org/abs/2405.00332 — contamination motivation;
  `docs/research/5_language_as_medium.md:138` (via
  `docs/baseline_report.md:165`).
- Yao et al., 2024. Data Contamination Can Cross Language Barriers.
  EMNLP 2024. https://arxiv.org/abs/2406.13236 — pro1 DiD motivation;
  `docs/baseline_report.md:164`.
- Artetxe et al., 2020. Translation Artifacts in Cross-lingual
  Transfer. https://arxiv.org/abs/2004.04721 — MT-benchmark caveat;
  `docs/research/5_language_as_medium.md:130`.
- Kudugunta et al., 2023. MADLAD-400. NeurIPS 2023 D&B.
  https://arxiv.org/abs/2309.04662 — exposure cliff counts;
  `docs/research/5_language_as_medium.md:224`.
- GlotLID (identifies all study languages).
  https://arxiv.org/abs/2310.16248 — LID caveat;
  `docs/research/5_language_as_medium.md:130`.
- Kocmi et al., 2023. GEMBA (LLM judges overestimate low-resource
  quality). https://arxiv.org/abs/2302.14520 — judge leniency;
  `docs/research/5_language_as_medium.md:130`.
- Kocmi et al., 2024. Error Span Annotation (ESA): score plus
  severity-marked error spans. WMT 2024.
  https://arxiv.org/abs/2406.11580 — the judge-output schema
  (`spans` via `review_import.normalize_spans`, `esa_score` via
  `parse_annotation`); `paper/JUDGE_PROTOCOL.md`.
- xCOMET. https://arxiv.org/abs/2310.10482 ; MetricX-24.
  https://arxiv.org/abs/2410.03983 — QE coverage split;
  `docs/research/5_language_as_medium.md:130`.
- MQM taxonomy. https://arxiv.org/abs/2104.14478 — error-span
  reference; `docs/research/5_language_as_medium.md:130`.
- Min-K% contamination check. https://arxiv.org/abs/2310.16789 —
  detection toolbox; `docs/research/5_language_as_medium.md:138`.
- Petrov et al., 2023 (tokenized length differs up to 15x across
  languages). https://arxiv.org/abs/2305.15425 — fertility stakes;
  `docs/research/2_preliminaries_fundamentals.md:20`.

## Inference and statistics (methods section)

- Miller, 2024 (evaluation statistics; clustered SE / cluster
  bootstrap). https://arxiv.org/abs/2411.00640 — the stats reference;
  `docs/research/5_language_as_medium.md:138`.
- Bowyer et al., 2025 (intervals below nominal coverage at small n).
  https://arxiv.org/abs/2503.01747 — Wilson-vs-bootstrap rule;
  `docs/methodology.md:320`.
- Card et al., 2020 (power framing).
  https://arxiv.org/abs/2010.06595 —
  `docs/research/5_language_as_medium.md:138`.
- Dodge et al., 2020 (finetuning seed variance).
  https://arxiv.org/abs/2002.06305 — replicate rule;
  `docs/research/5_language_as_medium.md:138`.
- Dror et al., 2017 (replicability recipe for multiple
  comparisons). https://arxiv.org/abs/1709.09500 —
  `docs/research/5_language_as_medium.md:138`.
- Holm, 1979 (step-down procedure; Scand. J. Statist.) — STANDARD.
- Benjamini and Hochberg, 1995 (FDR control; JRSS-B) — STANDARD.
- Schuirmann, 1987 (TOST equivalence; J. Pharmacokin. Biopharm.) —
  STANDARD, re-verify.
- McNemar, 1947 / Wilson, 1927 — STANDARD textbook.

## Models (Hub ids + cards; reports where the repo names one)

- Qwen/Qwen3.5-2B (finetuning primary):
  https://huggingface.co/Qwen/Qwen3.5-2B ; recipe report
  https://arxiv.org/abs/2505.09388.
- meta-llama/Llama-3.2-3B-Instruct (contrast):
  https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
  (card carries the report link).
- google/gemma-3-4b-it (baseline primary):
  https://huggingface.co/google/gemma-3-4b-it (card carries links).
- google/gemma-4-12B-it (pinned judge):
  https://huggingface.co/google/gemma-4-12B-it ;
  `docs/research/6_model_landscape.md`.
- Qwen/Qwen3.5-9B (judge fallback 1):
  https://huggingface.co/Qwen/Qwen3.5-9B .
- mistralai/Mistral-Small-3.2-24B-Instruct-2506 (judge fallback 2):
  https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506 .

## Tools and infrastructure (cite by name + docs)

- Inspect AI (evals): https://inspect.aisi.org.uk/ (in README).
- Adaption SDK (translation, AutoScientist design record):
  https://docs.adaptionlabs.ai/ (in README).
- TRL + PEFT (sft/preference backends on Modal): HuggingFace
  libraries, `trl` and `peft` packages (`pyproject.toml`).
- vLLM 0.33.0 (Modal serving): `pipeline/evals/serve_modal.py`.
- Modal (GPU compute), wandb + Weave (tracking): named in
  `docs/reproducibility.md` and `docs/tracking.md`.
