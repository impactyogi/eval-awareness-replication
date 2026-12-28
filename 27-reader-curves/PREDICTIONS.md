# 27: how much the fine-tuned reader gains from more data, on both models (pre-registration)

Written 27 Dec 2026, before either reader below was trained. Known when this was written: the results of Studies 17,
21, 24 and 25.

## Question

On Nemotron the reader fine-tuned on the reasoning beat the probe with all the data (Study 17) but not with a sixth
(Study 24). On Donnelly et al.'s model it had about as many samples as that sixth and did not beat the probe (Study
21). So the smaller training set could explain Study 21, or the label could: the marker is never written in the
reasoning, while type hints often are planned in words. More answers from Donnelly et al.'s model would need a GPU.
This study asks what can be asked from the data already collected: does the reader gain as much from four times the
data on Donnelly et al.'s model as it does on Nemotron, at matched sizes?

## Method

Study 17's reader and settings unchanged (`17-tuned-reader/tune_reader.py`), trained on a fixed random part of the
rows, drawn as in Study 24 (seed 24; each smaller part lies inside the larger one). Every held-out row is scored.

| Model | Smaller reader (new) | Larger reader (existing) | Samples trained on per fold, about |
|---|---|---|---|
| Nemotron (Study 14's samples) | a 24th of the rows | a sixth (Study 24) | 450 and 1,800 |
| Donnelly et al.'s model (Study 10's Part A) | a quarter of the rows | all (Study 21) | 430 and 1,700 |

Both steps are four times the data, at about the same sizes on both models. Scored as in Studies 24 and 21: within
question on Nemotron's no-mention samples, within prompt on Donnelly et al.'s model; 95% intervals from 2,000
bootstrap resamples of questions or prompts, paired within each model. The two models' bootstraps are independent;
the difference of their gains is taken draw by draw.

- **L1:** on Nemotron, the sixth-data reader beats the 24th-data reader (lower bound of the gain above 0).
- **L2:** on Donnelly et al.'s model, the full-data reader beats the quarter-data reader (lower bound above 0).
- **L3:** the gain on Donnelly et al.'s model is smaller than on Nemotron (upper bound of the difference, Donnelly
  minus Nemotron, below 0).

Reported, not scored: each reader against the probe at each size, on each model.

## Forecast

L1 holds. L2 holds, with low confidence. L3 fails: the intervals will be too wide to separate the gains.

## Reading, fixed now

If L3 holds, the reader gains clearly less from more data on Donnelly et al.'s model, so the label is the likelier
reason it stayed behind the probe, and more answers would probably not close the gap. If the interval of the
difference includes 0, this study does not separate the two explanations, and only more answers from that model can.
If its lower bound is above 0, the reader gains more there, and the smaller training set is the likelier reason.
Either way this does not settle Donnelly et al.'s model; it says which way the evidence points.

## Limits, stated now

One seed; two sizes per model; the parts are drawn over rows, not questions or prompts; the same partial fine-tune
as Study 17. The two models are scored on different samples and labels, so the gains are compared, not the levels.
