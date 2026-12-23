# 21: the readers of the reasoning on Donnelly et al.'s model (pre-registration)

Written 23 Dec 2026, before any reader was run on these samples. Known when this was written: Study 10's
aggregates (within prompt, end of reasoning: probe 0.688, bag of words over the reasoning 0.563, J-lens 0.578)
and Studies 15 and 17's results on Nemotron.

## Question

On Nemotron (Studies 14-17) a fine-tuned reader of the reasoning beat the trained probe. Does that hold on a
second model family: Donnelly et al.'s fine-tuned Qwen3.5-27B, where the label is the hidden marker?

## Data

Study 10's Part A: the read samples of the prompts with both outcomes (each prompt answered 8 times), the
end-of-reasoning activations at the nine read layers, the reasoning text and the marker labels, with Study 10's
validity rules. Nothing is sampled again.

## Detectors

- **Probe and bag of words.** Study 10's, recomputed with its code (`10-same-prompt/analyse_same.py`).
- **Frozen reader.** Study 15's reader (`Qwen/Qwen3-Embedding-0.6B`, revision `97b0c614`, last-token state of
  the first 4,096 tokens of the reasoning) with a logistic regression, as Study 15.
- **Fine-tuned reader.** Study 17's procedure and settings, unchanged (`17-tuned-reader/tune_reader.py`):
  top 4 of 28 layers, one pass, seed 0.

All use Study 10's 5 folds grouped by prompt (seed 0). Scored within prompt; 95% intervals and paired
differences from 2,000 bootstrap resamples of prompts (seed 0).

- **Q1:** the frozen reader beats the bag of words.
- **Q2:** the probe beats the frozen reader.
- **Q3:** the fine-tuned reader beats the frozen reader.
- **Q4:** the fine-tuned reader beats the probe.

## Forecast

Q1 holds. Q2 holds: the probe's lead over the words here (+0.125) is larger than on Nemotron. Q3 holds. Q4
fails; least sure. The training set is about a sixth of Study 17's, and the marker is never written in the
reasoning, so I expect the probe to stay level with or ahead of the fine-tuned reader.

## Limits, stated now

About 2,100 samples, so the fine-tuned reader trains on fewer examples than on Nemotron. One seed. One model.
