"""MAPLE inference for the pre-aligned H5 matrix."""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL))
from models.CT import ContrastiveEncoder


def distances(x, ref, health, disease):
    d = cdist(x, ref)
    return d[:, health].mean(axis=1), d[:, disease].mean(axis=1)


def reference(group):
    with h5py.File(MODEL / "data" / f"{group.lower()}_risk_scores.h5ad") as f:
        ref, obs = f["X"][:], f["obs"]
        health, disease = obs["health_label"][:], obs["disease_label"][:]
        young = obs["age"][:] < 20
        target = "stroke" if group == "CVD" else "type 2 diabetes"
        categories = obs["disease/categories"].asstr()[:]
        primary = np.isin(obs["disease/codes"][:], np.flatnonzero(categories == target))

    h, d = distances(ref, ref, health, disease)
    h_lo, h_hi = np.quantile(h[young], 0.25), np.quantile(h[primary], 0.75)
    d_lo, d_hi = np.quantile(d[primary], 0.25), np.quantile(d[young], 0.75)
    return ref, health, disease, h_lo, h_hi, d_lo, d_hi


@torch.no_grad()
def predict_group(data, group, config):
    ref, health, disease, h_lo, h_hi, d_lo, d_hi = reference(group)
    encoder = ContrastiveEncoder(feature_channel=config["feature_size"],
                                 hidden_list=list(map(int, config["encoder_hidden_str"].split(","))),
                                 h_dim=config["latent_size"])
    checkpoint = torch.load(MODEL / config["checkpoint_path"], map_location="cpu", weights_only=True)
    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    del checkpoint
    encoder.eval()

    scores = np.empty(len(data["X"]))
    for start in range(0, len(scores), 128):
        batch = slice(start, start + 128)
        beta = np.asarray(data["X"][batch], dtype=np.float32)
        h, d = distances(encoder(torch.from_numpy(beta)).numpy(), ref, health, disease)
        score_h = np.clip((h - h_lo) / (h_hi - h_lo), 0, 1)
        score_d = 1 - np.clip((d - d_lo) / (d_hi - d_lo), 0, 1)
        scores[batch] = (score_h + score_d) / 2

    return pd.DataFrame(dict(group=group, row_0based=np.arange(len(scores)),
                             sample_id=data["sample_id"].asstr()[:],
                             project_id=data["project_id"].asstr()[:],
                             disease=data["disease"].asstr()[:], Risk_score_norm=scores))


def predict_maple(matrix, output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(123)
    config = json.loads((MODEL / "config.json").read_text())
    with h5py.File(matrix) as f:
        groups = [predict_group(f[g], g, config[f"args_{g.lower()}"]) for g in ("CVD", "T2D")]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(groups).to_csv(output, index=False, float_format="%.17g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()
    predict_maple(args.input_path, args.output_path)
