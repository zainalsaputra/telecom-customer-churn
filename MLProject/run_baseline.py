"""Run the existing baseline script as an MLflow Project entry point."""

import os
import runpy
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODELLING_DIR = REPOSITORY_ROOT / "modelling"
SCRIPT = MODELLING_DIR / "modelling.py"

# MLflow Projects creates a wrapper run. The modelling script manages
# its own per-model runs, so prevent it from resuming the wrapper run.
os.environ.pop("MLFLOW_RUN_ID", None)
sys.path.insert(0, str(MODELLING_DIR))

runpy.run_path(str(SCRIPT), run_name="__main__")
