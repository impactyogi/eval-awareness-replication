# Week 3: near-duplicate sensitivity (exploratory, not pre-registered)

**Status:** run after the Week 3 results (first on 4 Dec 2026), so it is exploratory. It doesn't change
any pre-registered verdict. Script: `natural/dedup_sensitivity_week3.py` (rerun 8 Dec 2026, output
identical to the 4 Dec run).

**Why:** 42 of Qwen3.8's 65 WildChat positives are one repeated "Prove that…" prompt family. A
cross-validated text model can score well by memorising a family that appears in both training and test
folds.

**Method** (rule fixed before results): prompts are near-duplicates if their word-3-shingle Jaccard
similarity is ≥ 0.5 (also 0.3 and 0.7). Families are connected components.
- **Check A:** keep one prompt per family.
- **Check B:** keep all prompts, and cross-validate the text models with whole families held out
  together.

The lens isn't refitted, so in check B its AUROC equals Week 3's.

| Model | Jaccard | Check | Positives | J-lens | Bag-of-words | Text |
|---|---|---|---|---|---|---|
| Qwen3.6 | 0.3 | A | 21 | 0.666 [0.537, 0.787] | 0.699 [0.571, 0.820] | 0.698 [0.570, 0.818] |
| Qwen3.6 | 0.3 | B | 70 | 0.439 [0.381, 0.505] | 0.573 [0.506, 0.641] | 0.633 [0.577, 0.689] |
| Qwen3.6 | 0.5 | A | 27 | 0.590 [0.474, 0.705] | 0.743 [0.646, 0.830] | 0.744 [0.646, 0.832] |
| Qwen3.6 | 0.5 | B | 70 | 0.439 [0.381, 0.505] | 0.623 [0.563, 0.685] | 0.690 [0.623, 0.753] |
| Qwen3.6 | 0.7 | A | 31 | 0.527 [0.432, 0.625] | 0.776 [0.689, 0.855] | 0.772 [0.683, 0.851] |
| Qwen3.6 | 0.7 | B | 70 | 0.439 [0.381, 0.505] | 0.568 [0.501, 0.639] | 0.597 [0.524, 0.672] |
| Qwen3.8 | 0.3 | A | 10 | 0.613 [0.456, 0.768] | 0.750 [0.653, 0.839] | 0.751 [0.654, 0.840] |
| Qwen3.8 | 0.3 | B | 65 | 0.541 [0.483, 0.596] | 0.788 [0.764, 0.814] | 0.824 [0.800, 0.846] |
| Qwen3.8 | 0.5 | A | 17 | 0.500 [0.395, 0.618] | 0.848 [0.772, 0.920] | 0.846 [0.769, 0.919] |
| Qwen3.8 | 0.5 | B | 65 | 0.541 [0.483, 0.596] | 0.725 [0.691, 0.758] | 0.704 [0.670, 0.740] |
| Qwen3.8 | 0.7 | A | 19 | 0.445 [0.351, 0.554] | 0.845 [0.768, 0.916] | 0.845 [0.767, 0.914] |
| Qwen3.8 | 0.7 | B | 65 | 0.541 [0.483, 0.596] | 0.764 [0.735, 0.794] | 0.772 [0.744, 0.801] |

**Reading:**
- **Qwen3.8's text AUROC of 0.966 was inflated by the repeated family.** With families controlled, text
  scores 0.70–0.85.
- **Text still beats the lens.** Its point estimate is higher in all 12 checks. In check B (all
  positives kept), text's interval is entirely above the lens's for both models at every cut-off.
- **Check A is indicative only.** It leaves 10–31 positives, mostly below the project's 30-per-class
  rule, and the intervals there overlap.
- **Qwen3.6 also has a 21-prompt family,** not just Qwen3.8.
- **WildChat is full of repeats:** at Jaccard 0.5, about 2,000 prompts collapse to 950 families.
