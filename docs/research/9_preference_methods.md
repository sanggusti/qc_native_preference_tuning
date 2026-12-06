# Preference-tuning and RL methods vs DPO: 2024-2026 evidence survey

Scope: alternatives to DPO for small models (1-4B), small data (1k-10k
pairs), reasoning/math tasks, and low-resource/multilingual settings.
Surveyed 2026-12-06; all numbers are author-reported.

## 1. DPO-family successors and fixes

- **ORPO** (Hong et al., arXiv:2403.07691, EMNLP 2024): single-stage
  SFT+preference (NLL on chosen + lambda * odds-ratio penalty). No
  reference model, no second phase. Lambda ~0.2-0.25. Phi-2 (2.7B)
  71.8% AlpacaEval-1; Mistral-7B up to 12.2% AlpacaEval-2, 66.2%
  IFEval, beating larger SFT+DPO stacks on UltraFeedback alone. Most
  relevant DPO-successor at 1-4B: validated 125M-7B, halves memory.
- **SimPO** (Meng et al., arXiv:2405.14734, NeurIPS 2024):
  reference-free, length-normalized (reward = mean logprob/token).
  LR is the critical knob (3e-7 to 1e-6); beta much larger than DPO
  (2.0 Mistral/Llama-3-8B, up to 10 Gemma-2-9B); gamma 0.5-1.6.
  +3.6-4.8 AlpacaEval-2 LC over best baseline; Llama-3-8B-Base DPO
  18.2/15.5/15.9 vs SimPO 22.0/20.3/23.4 (LC/WR/Arena-Hard).
  Gemma-2-9B-it-SimPO rank 1 <10B on Chatbot Arena.
- **KTO** (Ethayarajh et al., arXiv:2402.01306, ICML 2024): binary
  desirable/undesirable labels instead of pairs (Kahneman-Tversky
  weighting). Matches/beats DPO 1B-30B without prior SFT. Key
  reasoning datum: Zephyr-beta DPO->GSM8K 40.0 vs KTO->53.5 (+13.5).
  Directly consumes unpaired correct/incorrect traces from a verifier.
- **IPO/PsiPO** (Azar et al., arXiv:2309.06657): squared loss instead
  of Bradley-Terry; beats DPO (25.0 vs 20.6) but subsumed by RAINBOWPO.
- **R-DPO** (Park et al., arXiv:2404.19733): length penalty on the
  reward; SimPO/LN-DPO solve it more cleanly.
- **MallowsPO** (Chen et al., arXiv:2405.14953): dispersion-weighted
  pairs; small consistent gains over DPO/IPO.
- **WPO** (Zhou et al., arXiv:2406.11827): importance-weights offline
  pairs toward the current policy (simulated on-policy). 24.4 vs DPO
  20.6; WPO+IPO hybrid 29.4 (best in table). Takeaway: on-policyness
  matters more than loss shape.
- **DPOP** (Pal et al., arXiv:2402.13228): THE fix for DPO on
  reasoning. Standard DPO can minimize loss while lowering P(chosen),
  worst on low-edit math pairs: post-edit logprob falls -0.37 (ref)
  to -1.82 under DPO on 900 MetaMath samples; DPOP restores -0.26.
  Recipe: lambda*max(0, log ref/chosen ratio) inside the sigmoid
  (Smaug-72B: beta=0.3, lambda=50). Never run vanilla DPO on
  math-correction pairs; log P(chosen) during training regardless.
- **RAINBOWPO** (arXiv:2410.04203, ICLR 2025): unifies 7 axes;
  combined variants beat any single one. Practical reading: always
  length-norm + SFT-loss-on-chosen, then pick SimPO/DPOP/WPO as base.

## 2. Online and mixed RL

- **Tulu-3 stack** (Lambert et al., arXiv:2411.15124): the open
  reference is SFT -> LN-DPO -> RLVR-with-PPO. RLVR reward = 10 if
  verifier accepts else 0. Gains over DPO at 8B: GSM8K 84.3->87.6
  (+3.3), MATH 42.0->43.7 (+1.7). RLVR sharpens what the model can
  already sample; it does not teach new reasoning.
- **RLOO** (Ahmadian et al., arXiv:2402.14740, ACL 2024): REINFORCE
  leave-one-out over k=4 samples, no critic. Beats PPO by
  10-32 win-rate points and beats DPO. Simpler tuning, ~half PPO
  memory. The multilingual evidence (below) makes it the online
  default.
- **GRPO** (Shao et al., arXiv:2402.03300): critic-free group-relative
  advantages + KL (beta=0.04). DeepSeekMath-RL: ~144k CoT prompts,
  G=64, LR 1e-6. Engine inside R1 and nearly all 2025 open reasoning
  RL (TRL GRPOTrainer). Needs sampling budget: G>=6-8 minimum.
  Directly on-point: Reinforcement Learning with Semantic Rewards
  (arXiv:2605.14366) trains Qwen3-4B-Instruct with LoRA rank 64 /
  alpha 128 on attention + MLP for Tibetan expansion (GRPO, G=8,
  temp 0.8, LR 5e-7, 1 epoch from cold start).
- **REINFORCE++** (Hu et al., arXiv:2501.03262): critic-free with
  global-batch advantage normalization; works at k>=1, degrading
  gracefully where GRPO/RLOO groups go all-correct/all-wrong. Best
  choice when sampling budget forces small G.
- **R1 lineage** (DeepSeek-R1, arXiv:2501.12948): R1-Zero (GRPO + rule
  rewards, zero SFT): AIME-24 15.6->71%+ with emergent long CoT. Full
  R1 (cold-start SFT + RL + rejection-sampled SFT + final RL): 79.8%
  AIME-24, matching o1. TinyZero reproduces emergence at 3B for ~$30
  but documents the floor: 0.5B fails to learn reasoning at all.
- **Qwen3 recipe** (arXiv:2505.09388): cold-start SFT (hard filtering)
  -> GRPO on just 3,995 query-verifier pairs (235B AIME-24 70.1->85.1
  over 170 steps) -> fusion SFT -> general RL. Small models are
  strong-to-weak distilled at ~1/10 GPU-hours: even Qwen does not run
  full RL on small models.

## 3. Rejection-sampling finetuning (RFT / RAFT / ReST)

- **RFT** (Yuan et al., arXiv:2308.01825): sample k=100 chains, keep
  correct, dedup, refinetune. LLaMA-7B GSM8K: SFT 35.9% -> RFT 41.7%
  (single teacher) -> 49.3% (multi-teacher/multi-temp, +13.4).
  Distinct-path count matters more than volume; weaker models gain
  more. RFT gains grow log-linearly, slower than SFT gains.
- **RAFT/ReST(-EM)**: same loop formalized. RAFT (positives-only)
  competitive with GRPO/PPO on math-verifiable tasks with faster
  early convergence (arXiv:2504.11343): positives carry most of the
  signal. Is it RL or Data (arXiv:2610.25812, Oct 2026 preprint,
  provisional): GRPO beats one-shot RFT by 8.4-10.9 pts held-out on a
  procedural counting task (Qwen3-4B-Base + LoRA, matched budgets);
  iterated RFT recovers 3.2 of the 10.9-pt gap. Synthesis: RFT is the
  cheap majority of RL gains on verifiable tasks; GRPO adds the rest
  via negatives at much higher sampling cost.
- Warning (ReST): iterate against a verifier, not a learned RM
  (RM scores rise while human preference saturates after ~1 step).

## 4. Reasoning distillation at small scale

- **R1-distill**: 800k curated R1 traces into dense students.
  R1-Distill-Qwen-1.5B (from Math-1.5B): AIME-24 28.9, MATH-500 83.9.
  Motivation: small models should inherit, not discover, reasoning.
- **s1** (Muennighoff et al., arXiv:2501.19393): 59k questions ->
  difficulty/diversity/quality filters -> s1K (1,000 traces, Gemini
  Flash Thinking). Qwen2.5-32B AIME-24 26.7->50.0. Recipe transfers;
  absolute scores do not transfer to 1-4B.
- **LIMO** (Ye et al., arXiv:2502.03387): 817 curated traces;
  Qwen2.5-32B to 57.1% AIME, 94.8% MATH. Less-Is-More at 32B on a
  math-rich base; at 1-4B expect format imitation, not jumps.

## 5. What breaks at 1-4B / 1k-scale

- **DPO family:** chosen-likelihood collapse on low-edit math pairs
  (DPOP: -0.37 -> -1.82); collapse when pi(chosen) and pi(rejected)
  sink together; gradient starvation when base P(correct) ~= 0. 1k
  pairs viable for style, thin for reasoning; KTO's unpaired labels
  stretch 1k further.
- **GRPO/RLOO/RLVR:** needs the base to sample correct answers
  sometimes; all-correct/all-wrong groups give zero advantage (the
  small-model killer). Viable floor: instruct/math-tuned 1.5B+,
  G>=6-8, thousands of intermediate-difficulty prompts, verifiable
  reward. 1B-class GRPO reports are weak-to-negative.
- **RFT/RAFT:** fails when the teacher cannot produce correct diverse
  traces in-domain; multi-teacher/multi-temp diversity is load-bearing
  (41.7 -> 49.3). Needs a stronger teacher or the 3B+ self-loop.
- **s1/LIMO-style:** the 1k-miracle is a 32B phenomenon; at 1-4B the
  same traces give format imitation. R1-distill-1.5B works via 800k
  traces + a math base, not 1k.
- **Multilingual (Dang et al., Cohere/Aya, arXiv:2407.02552, EMNLP
  2024):** Aya-23-8B, 23 languages. RLOO 54.4% vs DPO 43.8% avg win
  rate (+10.6); unseen-language transfer up to +8.3 for RLOO;
  5-language training already transfers broadly. DPO transfers
  weakly. Complementary (Li et al., arXiv:2406.16235): English-only
  DPO detoxifies mGPT-1.3B across 17 languages (46.8% -> 3.9%) --
  shallow behaviors transfer zero-shot, reasoning does not.
  Implication: low-resource adaptation wants online sampling or
  target-language traces, not English-only offline DPO.

## 6. Rankings for this project

**Fixing SFT-induced reasoning degradation:**
1. Verifier-filtered RFT/RAFT on self-sampled correct traces (Yuan
   et al., arXiv:2308.01825; arXiv:2504.11343): cheapest direct
   repair, no RM, no pairs; multi-temp diversity required.
2. GRPO-RLVR (or REINFORCE++ on small budgets): current standard
   sharpener (Tulu-3 +3.3 GSM8K at 8B; +8.4-10.9 over one-shot RFT per
   arXiv:2610.25812, provisional preprint). Needs RFT-stage sampling
   ability.
3. DPOP (or SimPO) with SFT loss if staying offline: never vanilla
   DPO on math pairs (Pal et al., arXiv:2402.13228); SimPO adds
   length-debiasing (Meng et al., arXiv:2405.14734).

**Low-resource language adaptation:**
1. RLOO with multilingual reward/verifier (Dang et al.,
   arXiv:2407.02552): +10.6 over DPO, +8.3 unseen transfer; train on
   5+ related languages.
2. ORPO (single-stage, validated to 125M; Hong et al.,
   arXiv:2403.07691) or KTO (unpaired labels; GSM8K 40.0->53.5 over
   DPO, Ethayarajh et al., arXiv:2402.01306) as the offline baseline.
3. Target-language reasoning-trace distillation (R1-distill/s1-style
   with translated traces): lifts base P(correct) off zero so RLOO
   becomes viable; expect procedure transfer, not 32B-level jumps.
