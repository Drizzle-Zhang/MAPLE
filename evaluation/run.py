#!/usr/bin/env python3
"""Run MAPLE, CSL and Direct EpiScore on the test matrix."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from baselines import score
from evaluate import evaluate
from predict_maple_h5 import predict_maple


if __name__ == "__main__":
    os.umask(0o077)
    matrix = ROOT / "test_data/CVD_T2D_test_methylation.h5"
    with TemporaryDirectory(prefix="maple-") as temp_dir:
        maple = Path(temp_dir) / "MAPLE_scores.csv"
        cox = Path(temp_dir) / "Cox_scores.csv"

        predict_maple(matrix, maple)
        rows = score.predict(matrix, "CVD") + score.predict(matrix, "T2D")
        pd.DataFrame(rows, columns=score.HEADER).to_csv(cox, index=False)
        evaluate(maple, cox, ROOT / "results/evaluation")
