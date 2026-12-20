"""End-to-end pipeline: generate -> validate/clean -> features -> train -> evaluate.

    python -m clinicflow.pipeline
"""
from __future__ import annotations

import argparse
from pathlib import Path

from clinicflow import config as C
from clinicflow.evaluation.report import write_report
from clinicflow.features.build import build_features
from clinicflow.ingestion.synthetic import generate_hourly_visits
from clinicflow.models.train import train
from clinicflow.preprocessing.clean import load_and_clean, sha256_of


def run_all(data_dir: Path | None = None, artifact_dir: Path | None = None,
            report_dir: Path | None = None, start: str = C.DATA_START,
            end: str = C.DATA_END, seed: int = C.SEED, write_report_files: bool = True) -> dict:
    root = Path(data_dir) if data_dir else C.ROOT / "data"
    artifact_dir = Path(artifact_dir) if artifact_dir else C.ARTIFACT_DIR
    report_dir = Path(report_dir) if report_dir else C.REPORT_DIR

    raw_path = root / "raw" / C.RAW_FILE
    clean_path = root / "processed" / C.CLEAN_FILE
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    generate_hourly_visits(start, end, seed).to_csv(raw_path, index=False)  # raw kept untouched
    clean = load_and_clean(raw_path, clean_path)
    feats = build_features(clean)
    result = train(feats, artifact_dir, raw_sha256=sha256_of(raw_path))
    if write_report_files:
        result["metrics"] = write_report(result, clean, report_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ClinicFlow AI pipeline")
    parser.add_argument("--seed", type=int, default=C.SEED)
    args = parser.parse_args()
    result = run_all(seed=args.seed)
    m = result["metrics"]
    print("demand MAE  baseline / GBM:",
          round(m["demand"]["Seasonal naive (baseline)"]["mae"], 3), "/",
          round(m["demand"]["Gradient boosting (final)"]["mae"], 3))
    print("wait   MAE  baseline / GBM:",
          round(m["wait"]["Seasonal naive (baseline)"]["mae"], 3), "/",
          round(m["wait"]["Gradient boosting (final)"]["mae"], 3))
    print("reports written to", C.REPORT_DIR)


if __name__ == "__main__":
    main()
