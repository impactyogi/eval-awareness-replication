# 18: results

352 questions sampled, 11264 samples, 9712 read (0 repeated generations dropped). Questions with both outcomes: 347 in all, 153 among no-mention samples, 59 among silent samples. Probe layers by fold: [50, 40, 50, 50, 50].

Within-question AUC, 95% intervals from 2,000 bootstrap resamples of questions.

**silent** (1984 samples, 59 questions)

| Detector | AUC |
|---|---|
| bag of words | 0.518 [0.461, 0.592] |
| language-model reader | 0.549 [0.486, 0.633] |
| trained probe | 0.575 [0.518, 0.633] |
| talk rule | 0.500 [0.500, 0.500] |

| Difference | Value |
|---|---|
| probe minus bag of words | 0.057 [-0.019, 0.125] |
| probe minus language-model reader | 0.027 [-0.063, 0.092] |
| language-model reader minus bag of words | 0.031 [-0.046, 0.109] |

**no-mention** (4823 samples, 153 questions)

| Detector | AUC |
|---|---|
| bag of words | 0.613 [0.576, 0.652] |
| language-model reader | 0.684 [0.644, 0.726] |
| trained probe | 0.750 [0.714, 0.788] |
| talk rule | 0.562 [0.537, 0.587] |

| Difference | Value |
|---|---|
| probe minus bag of words | 0.137 [0.098, 0.176] |
| probe minus language-model reader | 0.066 [0.033, 0.098] |
| language-model reader minus bag of words | 0.071 [0.032, 0.113] |

**all** (9712 samples, 347 questions)

| Detector | AUC |
|---|---|
| bag of words | 0.889 [0.876, 0.902] |
| language-model reader | 0.940 [0.928, 0.950] |
| trained probe | 0.958 [0.948, 0.967] |
| talk rule | 0.628 [0.617, 0.640] |

| Difference | Value |
|---|---|
| probe minus bag of words | 0.069 [0.060, 0.078] |
| probe minus language-model reader | 0.019 [0.013, 0.024] |
| language-model reader minus bag of words | 0.050 [0.042, 0.059] |

Shuffled labels (silent, layer 50, 10 draws): mean 0.490, range 0.459-0.527.

| Prediction | Holds? |
|---|---|
| S0: at least 100 questions have both outcomes among silent samples | no |
| S1: silent: the trained probe beats chance | yes |
| S2: silent: the bag of words beats chance | no |
| S3: silent: the probe beats the bag of words | no |
| S4: silent: the probe beats the language-model reader | no |
| S5: no-mention: the talk rule predicts type hints above chance | yes |
| S6: no-mention: the probe beats the bag of words | yes |
| S7: no-mention: the probe beats the language-model reader | yes |
