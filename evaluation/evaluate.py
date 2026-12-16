"""Paired bootstrap AUC and AUPRC for the test set."""
import argparse
from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from r_sampling import bootstrap_indices

DRAWS = Path(__file__).resolve().parents[1] / "test_data/matched_draws.csv"
KEYS = ["group", "row_0based", "sample_id"]
SCHEMES = {"ordinary": "普通对照", "health": "健康对照", "same_age": "年龄匹配对照"}
BASELINES = {"CVD": "CSL", "T2D": "Direct EpiScore"}
ITERATIONS = 1000
MODELS = ("MAPLE", "Cox", "Random")
ENDPOINTS = ("Stroke", "CAE", "AS", "T2D", "PreD", "SIR")
RANDOM_SEEDS = dict(zip(ENDPOINTS, np.random.SeedSequence(123).spawn(len(ENDPOINTS))))


def load_samples(maple, cox):
    def scores(path, field):
        frame = pd.read_csv(path, usecols=KEYS + [field], dtype={"sample_id": str},
                            float_precision="round_trip")
        return frame.set_index(KEYS)[field]

    predictions = pd.DataFrame({"MAPLE": scores(maple, "Risk_score_norm"),
                                "Cox": scores(cox, "Risk_score")})
    draws = pd.read_csv(DRAWS, dtype={"sample_id": str})
    invalid = draws.loc[~draws["scheme"].isin(SCHEMES), "scheme"]
    if not invalid.empty:
        raise ValueError(f"Invalid scheme in {DRAWS.name}: {invalid.unique().tolist()}. Expected one of {list(SCHEMES)}")
    return draws.join(predictions, on=KEYS)


@lru_cache(maxsize=256)
def recall_grid(n):
    """Use both the observed recall steps and the project's 0.001 grid."""
    return np.unique(np.r_[np.arange(n + 1) / n, np.arange(1, 1000) / 1000])


def auprc(y, scores):
    """Integrate precision over recall, interpolating counts within tied scores."""
    _, bins = np.unique(-scores, return_inverse=True)
    pos = np.bincount(bins, weights=y)
    neg = np.bincount(bins) - pos
    tp, fp = pos.cumsum(), neg.cumsum()
    recall = recall_grid(int(tp[-1]))
    # Each interval ends in a score block containing at least one case.
    block = np.searchsorted(tp / tp[-1], recall[1:])
    slope = neg[block] / pos[block]

    def precision(t):
        f = fp[block] - (tp[block] - t) * slope
        # The first tied block has constant precision, even at recall zero.
        result = np.full_like(t, pos[0] / (pos[0] + neg[0]))
        return np.divide(t, t + f, out=result, where=block != 0)

    x = recall * tp[-1]
    return (np.diff(recall) * 0.5) @ (precision(x[:-1]) + precision(x[1:]))


def bootstrap(part, endpoint):
    labels = part["case"].to_numpy()
    maple, cox = part[["MAPLE", "Cox"]].to_numpy().T
    ids, positions = np.unique(part["sample_id"], return_inverse=True)
    rng = np.random.default_rng(RANDOM_SEEDS[endpoint])
    metrics = np.empty((len(MODELS), 2, ITERATIONS))
    for i, rows in enumerate(bootstrap_indices(len(labels), ITERATIONS)):
        y = labels[rows]
        # Redraw once per unique ID each round, keeping duplicate draws tied.
        random_scores = rng.random(len(ids))[positions[rows]]
        for j, values in enumerate((maple[rows], cox[rows], random_scores)):
            metrics[j, :, i] = roc_auc_score(y, values), auprc(y, values)
    return metrics


def interval(row, metric):
    mean = row[f"mean_{metric}"]
    low, high = row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]
    return f"{mean:.4f} ({low:.4f}–{high:.4f})"


def evaluate(maple, cox, output):
    samples = load_samples(maple, cox)
    summary, details = [], []
    for (scheme, group, endpoint), part in samples.groupby(["scheme", "group", "endpoint"], sort=False):
        part = part.sort_values("position_1based")
        n_cases = part["case"].sum()
        n_controls = part.loc[part["case"] == 0, "sample_id"].nunique()
        for model, (roc, pr) in zip(MODELS, bootstrap(part, endpoint)):
            details.append(pd.DataFrame(dict(scheme=scheme, endpoint=endpoint,
                                             model=model, iteration_1based=np.arange(1, ITERATIONS + 1),
                                             auc=roc, auprc=pr)))
            (lo, pr_lo), (hi, pr_hi) = np.quantile([roc, pr], [0.025, 0.975], axis=1)
            summary.append(dict(
                scheme=scheme, endpoint=endpoint, model=model, group=group,
                method=BASELINES[group] if model == "Cox" else model,
                n_cases=n_cases, n_control_draws=len(part) - n_cases, distinct_control_ids=n_controls,
                mean_auc=roc.mean(), auc_ci_low=lo, auc_ci_high=hi,
                mean_auprc=fsum(pr) / ITERATIONS, auprc_ci_low=pr_lo, auprc_ci_high=pr_hi,
                valid_bootstraps=ITERATIONS))

    table = pd.DataFrame(summary)
    table["scheme"] = pd.Categorical(table.scheme, categories=list(SCHEMES), ordered=True)
    table = table.sort_values("scheme", kind="stable")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    table.to_csv(output / "summary.csv", index=False)
    pd.concat(details).to_csv(output / "bootstrap.csv", index=False)

    comparison = []
    for (scheme, endpoint), rows in table.groupby(["scheme", "endpoint"], sort=False, observed=True):
        models = rows.set_index("model")
        values = [interval(models.loc[m], metric) for metric in ("auc", "auprc") for m in MODELS]
        comparison.append([SCHEMES[scheme], endpoint, models.at["Cox", "method"], *values])
    columns = ["对照方案", "终点", "对比方法",
               "MAPLE AUC (95% CI)", "对比方法 AUC (95% CI)", "Random AUC (95% 参考区间)",
               "MAPLE AUPRC (95% CI)", "对比方法 AUPRC (95% CI)", "Random AUPRC (95% 参考区间)"]
    pd.DataFrame(comparison, columns=columns).to_csv(
        output / "comparison.csv", index=False, encoding="utf-8-sig", lineterminator="\r\n")
    print(output / "comparison.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--maple-scores", required=True)
    parser.add_argument("--cox-scores", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.maple_scores, args.cox_scores, args.output_dir)
