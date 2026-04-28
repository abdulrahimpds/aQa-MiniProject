"""Run the complete experiment suite."""

from __future__ import annotations

import argparse

from src.config import ensure_output_dirs
from src.evaluation import save_results_table
from src.config import RESULTS_DIR
from src.experiments import nn_generates_qnn_learns, qnn_generates_nn_learns, regularization


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AQA QML mini-project experiments.")
    parser.add_argument("--fast", action="store_true", help="Run a short smoke-test version of all experiments.")
    args = parser.parse_args()

    ensure_output_dirs()
    rows = []
    rows.extend(qnn_generates_nn_learns.run(fast=args.fast))
    rows.extend(nn_generates_qnn_learns.run(fast=args.fast))
    rows.extend(regularization.run(fast=args.fast))
    save_results_table(rows, RESULTS_DIR / "all_results.csv")


if __name__ == "__main__":
    main()
