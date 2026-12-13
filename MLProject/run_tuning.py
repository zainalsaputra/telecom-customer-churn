"""Run the existing tuning script as an MLflow Project entry point."""

import os
import runpy
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODELLING_DIR = REPOSITORY_ROOT / "modelling"
SCRIPT = MODELLING_DIR / "modelling_tuning.py"

# The tuning script manages its own MLflow run.
os.environ.pop("MLFLOW_RUN_ID", None)
sys.path.insert(0, str(MODELLING_DIR))

runpy.run_path(str(SCRIPT), run_name="__main__")
