# Full MAPLE evaluation

[run.py](run.py) uses the HDF5 test matrix to generate scores for MAPLE, CSL and Direct EpiScore. It evaluates six disease endpoints using ordinary, healthy and age-matched controls. For each endpoint and control scheme, the script draws 1,000 bootstrap samples with replacement. All methods use the same observations within each replicate to calculate AUROC and AUPRC.

Place the test matrix `CVD_T2D_test_methylation.h5` and the initial sampling list `matched_draws.csv` in `test_data/`. Place the model weights `CVD_ckpt.pt` and `T2D_ckpt.pt` in `checkpoints/`. Run the following command from the MAPLE repository root.

```bash
uv run --no-project --python 3.11 \
  --with-requirements evaluation/requirements.txt \
  python evaluation/run.py
```

The script writes the [method comparison](../results/evaluation/comparison.csv), [summary of metrics and intervals](../results/evaluation/summary.csv) and [individual bootstrap results](../results/evaluation/bootstrap.csv) to `results/evaluation/`, overwriting any existing files with the same names. It automatically deletes the per-sample scores when the evaluation finishes.

## Control selection criteria

We applied the following criteria when creating `matched_draws.csv`. During evaluation, the script resamples directly from this list.

### Age limits for ordinary controls

Under the `ordinary` scheme, we selected adults under 60 as controls for atherosclerosis (AS) and adults under 45 as controls for systemic insulin resistance (SIR). We chose these limits to reflect the intended use of each assessment. Most people in the target population for AS are under 60, and most in the target population for SIR are under 45.

### Why we excluded the LOLIPOP cohort from diabetes-related evaluations

Our review of the [LOLIPOP cohort (GSE55763)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE55763) found that a [follow-up study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5570525/) reported new cases of type 2 diabetes (T2D). The [publicly available sample metadata](https://pmc.ncbi.nlm.nih.gov/articles/PMC12458934/) do not identify which participants developed T2D during follow-up. To avoid misclassifying cases as controls, we excluded the cohort from all three control schemes for T2D, prediabetes (PreD) and SIR.
