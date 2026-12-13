# MLflow Project - Telco Customer Churn

This folder defines reproducible MLflow Project entry points. The existing model implementation remains in the repository's `modelling/` directory to avoid duplicating training code.

## Environment

From the repository root:

```bash
pip install -r requirements.txt
```

The MLflow Project Conda environment is declared in `conda.yaml`. To let MLflow create and manage that environment, omit `--env-manager local` from the commands below and ensure Conda is installed.

## Run baseline modeling

```bash
mlflow run ./MLProject --env-manager local
```

## Run hyperparameter tuning

```bash
mlflow run ./MLProject -e tuning --env-manager local
```

The scripts use the processed datasets in `preprocessing/processed/` and the local SQLite tracking database configured by `modelling/common.py`.

## GitHub Actions and Docker Hub

The workflow `.github/workflows/mlflow-cicd.yml` trains the baseline models, selects the best run by holdout F1 score, builds an MLflow serving image, and pushes two tags to Docker Hub.

Before triggering the workflow, create a Docker Hub repository named `telco-customer-churn`, then add these repository Actions secrets:

- `DOCKERHUB_USERNAME`: Docker Hub username.
- `DOCKERHUB_TOKEN`: Docker Hub access token (do not use or commit your account password).

In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**.

The workflow publishes a commit-specific image tag and the `latest` tag. It also uploads the MLflow database, model artifacts, and evaluation reports as a GitHub Actions artifact.
