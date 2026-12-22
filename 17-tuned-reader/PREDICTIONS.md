# 17: a fine-tuned reader of the reasoning (pre-registration)

Written 22 Dec 2026, before the reader was trained. Known when this was written: Studies 14-15's aggregates,
and the time and memory of one training step on the laptop used (24 GB of memory; machine model removed for publication).

## Question
CoTWatch (Namazifard, Schneider-Kamp and Galke Poech, arXiv 2612.30946) found that on Qwen3-8B a language model
fine-tuned on the whole prompt and reasoning beat a linear probe (mean AUC 0.91 against 0.88), for behaviours other
than evaluation awareness. Study 15's reader was frozen. Does fine-tuning it close the probe's lead?

## Data
Study 14's samples, labels, questions, folds (5, grouped by question, seed 0) and no-mention rule; the probe's
out-of-fold scores as refitted in Studies 15-16. Nothing is sampled again.

## Reader
`Qwen/Qwen3-Embedding-0.6B` (revision `97b0c614`), the first 4,096 tokens of the reasoning, the hidden state at
the last token into a linear head. A full fine-tune at 4,096 tokens does not fit in the laptop's memory, so only
the top 4 of 28 layers, the final norm and the head are trained; the rest stays frozen. For each fold: one pass
over the training folds' samples in a random order (seed 0), binary cross-entropy on the type-hint label,
AdamW (learning rate 2e-5 for the layers, 1e-3 for the head, weight decay 0.01), batch of 1 with gradients
accumulated over 16, gradient checkpointing, float32. The held-out fold is then scored once. Scored as Study
14: within-question AUC, 95% intervals and paired differences from 2,000 bootstrap resamples of questions (seed 0).

- **F1:** on no-mention samples, the fine-tuned reader beats the frozen reader (Study 15).
- **F2:** on no-mention samples, the probe beats the fine-tuned reader.
- **F3:** on all samples, the probe beats the fine-tuned reader.

## Forecast
F1 holds. F2 holds, with a lead below Study 15's 0.045; least sure. F3 fails: on all samples, where the
reasoning often names type hints, I expect the fine-tuned reader to match the probe.

## Limits, stated now
A partial fine-tune (4 of 28 layers) of a 0.6B model, one pass, one seed, no tuning of the training settings;
CoTWatch fine-tuned every layer of an 8B model. No label-shuffle check (each run takes about half a day).
Only aggregates are committed; the trained weights are not.
