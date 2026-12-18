# CVD CSL and T2D Direct EpiScore

This directory contains the original R scripts and weights for both models, along with `score.py`, a standalone script that scores MAPLE input data. The script requires Python 3 and NumPy, plus h5py for HDF5 input. Scoring runs on the CPU and requires no retraining or internet access.

## Run from the MAPLE repository root

Run both models on the test matrix in one command. The script writes the scores to a new file and stops if the output file already exists.

```bash
python3 baselines/score.py \
  --input_path test_data/CVD_T2D_test_methylation.h5 \
  --output_path results/predictions/Cox_standalone.csv
```

- Add `--model CVD` to run CSL only or `--model T2D` to run Direct EpiScore only. By default, each model scores its own HDF5 group.
- Each group must contain `X` (samples × CpG sites), `sample_id`, and `cpg_id`. The `project_id` and `disease` fields are optional. The script does not require metadata removed from the reduced matrix.
- Use `group`, `row_0based`, and `sample_id` to match output rows to the input. The `model` and `Risk_score` columns identify the model and its methylation score. The `n_cpg_used` and `n_cpg_model` columns report the number of matched CpG sites and the total number of sites in the model, respectively.

## Use the MAPLE example CSV

The first column contains CpG IDs. Each remaining column represents a sample, with its ID in the header row. By default, both models score the same sample columns. The example contains missing values, so the command below excludes any model CpG site with a missing value in at least one sample. This option applies only to CSV input. By default, the script raises an error on missing values. For your own analysis, first choose a way to handle missing values that suits your data.

```bash
python3 baselines/score.py \
  --input_path examples/input_data/Beta_values.csv \
  --drop-incomplete --output_path results/predictions/examples/Cox_output.csv
```

## Scoring methods and sources

| Method | Use in the MAPLE evaluation | Source |
|---|---|---|
| CVD CSL | Baseline for cardiovascular disease risk prediction | [Westerman et al.](https://github.com/kwesterman/meth_cvd/tree/8d97f779ba278dee49bc5b076fe4d701eac9e493/output/mrs_calculation) |
| T2D Direct EpiScore | Baseline for type 2 diabetes risk prediction | [Cheng et al.](https://github.com/marioni-group/episcores-diabetes-prediction/tree/22eebea219b23cc0d80a1333326b11b08fdbe91c/kora_validation) |
