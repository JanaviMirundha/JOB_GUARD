"""Run from a Colab clone after placing the EMSCAD CSV in data/."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(os.environ.get("JOBGUARD_ROOT", ROOT)),
        help="JobGuard checkout containing stage1.py and data/fake_job_postings.csv",
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    if not (project_root / "stage1.py").is_file():
        raise FileNotFoundError(f"JobGuard checkout not found at {project_root}")

    data_path = Path(
        os.environ.get(
            "JOBGUARD_DATA_PATH", str(project_root / "data" / "fake_job_postings.csv")
        )
    )
    split_paths = [
        project_root / "data" / "processed" / f"{name}.csv.gz"
        for name in ("train", "validation", "test")
    ]
    if not all(path.is_file() for path in split_paths):
        if not data_path.is_file():
            raise FileNotFoundError(
                "Upload the EMSCAD CSV or set JOBGUARD_DATA_PATH before training."
            )
        sys.path.insert(0, str(project_root))
        from stage1 import train as train_stage1

        train_stage1(data_path)

    command = [
        sys.executable,
        "-m",
        "stage2.train",
        "--split-dir",
        str(project_root / "data" / "processed"),
        "--output-dir",
        str(project_root / "models" / "stage2"),
        "--epochs",
        str(args.epochs),
        "--device",
        "cuda",
    ]
    subprocess.run(command, cwd=project_root, check=True)


if __name__ == "__main__":
    main()
