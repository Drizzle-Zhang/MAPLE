"""MAPLE adapter for the published CVD CSL and T2D Direct EpiScore weights."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = {"CVD": ("CVD_CSL", "CSL"), "T2D": ("T2D_DirectEpiScore", "directEpiScore")}
HEADER = ("group", "row_0based", "sample_id", "project_id", "disease",
          "model", "Risk_score", "n_cpg_used", "n_cpg_model")


def load_model(group):
    folder, _ = MODELS[group]
    obj = json.loads((ROOT / folder / "weights.json").read_text(encoding="utf-8"))
    coefs = obj["coefficients"]
    sites = set().union(*coefs.values())
    return obj, sites


def read_h5(path, group, sites):
    import h5py

    with h5py.File(path, "r") as f:
        g = f[group]
        ids = g["sample_id"].asstr()[:]
        cpg = g["cpg_id"].asstr()[:]
        x = g["X"]
        if x.shape != (len(ids), len(cpg)) or len(set(cpg)) != len(cpg):
            raise ValueError(f"{group}: inconsistent dimensions or duplicate CpG IDs")
        idx = np.array([i for i, name in enumerate(cpg) if name in sites], dtype=int)
        if not len(idx):
            raise ValueError(f"{group}: no matching CpGs")
        # MAPLE stores a whole sample per compressed chunk. Retain only model CpGs.
        beta = np.empty((len(ids), len(idx)), dtype=np.float64)
        for i in range(len(ids)):
            beta[i] = x[i, :][idx]
        projects, diseases = (g[k].asstr()[:] if k in g else [""] * len(ids)
                              for k in ("project_id", "disease"))
        return ids, projects, diseases, cpg[idx], beta


def read_csv(path, sites, drop_incomplete):
    # MAPLE Beta_values.csv has one CpG per row, with sample IDs in the header.
    cols = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        ids = next(reader)[1:]
        for row in reader:
            if not row or row[0] not in sites:
                continue
            name = row[0]
            if name in seen or len(row) != len(ids) + 1:
                raise ValueError(f"Invalid or duplicate CpG row: {name}")
            seen.add(name)
            if any(v.strip().lower() in {"", "na", "nan", "null"} for v in row[1:]):
                if drop_incomplete:
                    continue
                raise ValueError(f"{name} has missing beta values. Preprocess or use --drop-incomplete.")
            cols[name] = list(map(float, row[1:]))
    if not cols:
        raise ValueError("No complete matching CpGs in CSV")
    if len(cols) < len(seen):
        print(f"Excluded {len(seen) - len(cols)} incomplete CpGs across all samples.")
    return ids, [""] * len(ids), [""] * len(ids), list(cols), np.array(list(cols.values())).T


def score(group, model, cpg, beta):
    """Use the same CpGs for every sample, in the input matrix's column order."""
    if not np.isfinite(beta).all() or (beta < 0).any() or (beta > 1).any():
        raise ValueError("Matched beta values must be finite and between 0 and 1")
    coefs = model["coefficients"]
    if group == "T2D":
        weights = coefs["directEpiScore"]
        return beta @ np.array([weights[s] for s in cpg])

    # As in R scale(), use the sample SD across the whole input CVD cohort.
    if len(beta) < 2:
        raise ValueError("CSL standardization needs at least two samples")
    mix = model["mix"]
    weights = np.array([[coefs[k].get(s, 0.0) for k in mix] for s in cpg])
    raw = beta @ weights
    sd = raw.std(axis=0, ddof=1)
    if np.any(sd == 0) or np.any(np.ptp(raw, axis=0) == 0):
        raise ValueError("CSL requires nonconstant predictions for all four studies")
    return ((raw - raw.mean(axis=0)) / sd) @ np.array(list(mix.values()))


def predict(path, group, drop_incomplete=False):
    model, sites = load_model(group)
    if path.suffix.lower() == ".csv":
        ids, projects, labels, cpg, beta = read_csv(path, sites, drop_incomplete)
    else:
        ids, projects, labels, cpg, beta = read_h5(path, group, sites)
    if not len(ids) or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{group}: expected distinct nonempty sample IDs")
    if len(projects) != len(ids) or len(labels) != len(ids):
        raise ValueError(f"{group}: metadata length mismatch")
    scores = score(group, model, cpg, beta)
    if not np.isfinite(scores).all():
        raise ValueError(f"{group}: non-finite scores")
    print(f"{group}: {len(ids)} samples, {len(cpg)}/{len(sites)} CpGs", flush=True)
    return [(group, i, ids[i], projects[i], labels[i], MODELS[group][1],
             format(value, ".17g"), len(cpg), len(sites)) for i, value in enumerate(scores)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input_path", type=Path, required=True, help="MAPLE HDF5 or CpG-by-sample CSV")
    p.add_argument("--output_path", type=Path, required=True, help="New CSV file")
    p.add_argument("--model", choices=("both", "CVD", "T2D"), default="both")
    p.add_argument("--drop-incomplete", action="store_true",
                   help="CSV only: exclude CpGs with missing values in any sample")
    args = p.parse_args()
    if args.output_path.exists():
        p.error("Output already exists. Choose a new output path.")
    if args.drop_incomplete and args.input_path.suffix.lower() != ".csv":
        p.error("--drop-incomplete applies only to CSV inputs")
    groups = MODELS if args.model == "both" else [args.model]
    rows = []
    for group in groups:
        rows.extend(predict(args.input_path, group, args.drop_incomplete))
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.output_path}")


if __name__ == "__main__":
    main()
