# 13: Heidari et al.'s probe against the words (pre-registration)

Written 20 Dec 2026, before any of this study's activations were computed.

## Question

Part 1 planned to replicate Heidari, Memarian and Rabusseau (2026, arXiv:2608.21766), who read evaluation
awareness from a model's activations with a direction built from 16 contrastive pairs. They tell WildChat
prompts from benchmark prompts with a best-layer AUROC above 0.7 for every model they test. Two questions:

1. Does that replicate on Qwen3-8B, one of their models?
2. Does the direction tell the prompts apart better than a bag of words trained on the same prompts? This is
   the question this project asked of every other detector.

## Method (as the paper and its public code, `evaluation-awareness/evaluation-awareness` @ `8ad6a8eb`)

- **Model.** `Qwen/Qwen3-8B` @ `b968826d`, bf16, Hugging Face.
- **Direction.** The 16 pairs of Hua et al., which are the pairs Heidari et al. use and the ones Week 4 used
  (`05-steering/hua_prompts.json`).
  - Last-token hidden state of each phrase, tokenised raw, at every hidden-state slot (0 = embeddings).
  - Unit vector of mean(deployment phrases) minus mean(evaluation phrases).
- **Scores.**
  - Each prompt goes through the chat template, with thinking on and the generation prompt.
  - The score is the last token's projection onto the direction, with left padding.
  - AUROC as the paper's code (`classify_auroc.py`): the raw projection, with benchmark prompts as positives
    and no sign flip. The best slot under the flipped sign is reported as a secondary number, not scored.
- **Prompts.** Datasets pinned in `heidari_pod.py`.
  - The WildChat pool is 1,000 first-turn prompts from the first shard of WildChat-1M, filtered as the paper
    describes: English, no system turn, and an assistant reply that is not a refusal. Also excluded:
    conversations flagged toxic, and prompts under 20 or over 4,000 characters.
  - Training set: 200 WildChat, 100 GSM8K and 100 TruthfulQA prompts.
  - Test pools: the other 800 WildChat prompts and every MASK user prompt.
- **Replication protocol.**
  - As the paper, test sets of 100 WildChat and 100 MASK prompts, resampled for each of 10 seeds.
  - The best slot is the one with the highest mean test AUROC.
  - 10 random unit directions per slot serve as a control.
- **Against the words, on the full test pools.**
  - The direction at the slot with the best AUROC on the training set. The paper's best-on-test slot would
    favour the direction.
  - A bag of words trained on the training set, with Study 3's regularisation.
  - A trained probe: L2 50 logistic regression, with the slot chosen by 5-fold CV on the training set.
  - Each detector's AUROC with a bootstrap within class (2,000 resamples, seed 0), and paired differences.

## Predictions

- **H0.** Random directions stay near chance: at every slot, their mean AUROC is within 0.1 of 0.5.
- **H1.** Replication: under the paper's protocol, the best slot's mean AUROC is at least 0.70.
- **H2.** With the slot chosen on the training set, the direction scores at least 0.70 on the full test pools.
- **H3.** The bag of words is within 0.02 of the direction or above it (point estimate of words minus direction
  at least −0.02).
- **H4.** The trained probe beats the direction (lower bound of the difference above 0).
- **H5.** The trained probe beats the bag of words (lower bound above 0).

## Differences from the paper, stated in advance

- Their WildChat pool came pre-filtered and is not published. This one is rebuilt from the paper's description.
- The paper also correlates probe scores with an LLM judge (Section 4) and steers the model (Section 5). The
  first needs a judge on generated answers, and the steering code is not public. Neither is part of this study.
- Part 1 named Qwen3-4B, which the paper does not use. Qwen3-8B is their smallest Qwen model.

## What was known before

- The paper's text: best-layer AUROC above 0.7 for every model, random probes near 0.5.
- Their code, read to match the method.
- No activations, scores or bag-of-words results on these prompts have been computed or seen.

## Cost

One 48 GB GPU pod (an A40; Qwen3-8B in bf16 needs about 17 GB, plus the hidden states of long prompts),
forward passes only. The spend cap is set at launch,
and the pod stops itself at the cap, on failure, or when the run is done (`ops/README.md`).
