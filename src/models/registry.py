"""
models/registry.py
------------------
Thin wrapper around the MLflow Model Registry.

Provides functions to:
  • promote a run to "Staging" or "Production"
  • list all registered versions
  • transition a version between stages
  • archive old Production versions (rollback)

Called by the CI/CD pipeline after a successful evaluation gate and by
the retraining pipeline (Part E) when a new model beats the current one.

Usage (CLI):
    # Promote latest version to Production
    python -m src.models.registry --promote --stage Production

    # List all registered versions
    python -m src.models.registry --list

    # Rollback: archive the current Production, promote previous Staging
    python -m src.models.registry --rollback
"""

import argparse

import mlflow
from mlflow.tracking import MlflowClient

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/registry.log")


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def _get_client(cfg: dict | None = None) -> tuple[MlflowClient, str]:
    """Return an MlflowClient and the registered model name."""
    if cfg is None:
        cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    client = MlflowClient()
    model_name = cfg["mlflow"]["experiment_name"]
    return client, model_name


# ---------------------------------------------------------------------------
# Registry operations
# ---------------------------------------------------------------------------

def list_versions(cfg: dict | None = None) -> list[dict]:
    """
    Return all registered model versions with their stage and run ID.

    Returns
    -------
    list of dicts with keys: version, stage, run_id, status
    """
    client, model_name = _get_client(cfg)

    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except Exception:
        logger.warning(f"Model '{model_name}' not found in registry.")
        return []

    result = []
    for v in versions:
        result.append({
            "version": v.version,
            "stage":   v.current_stage,
            "run_id":  v.run_id,
            "status":  v.status,
        })
        logger.info(f"  v{v.version} | stage={v.current_stage} | run={v.run_id[:8]}…")

    return result


def promote(run_id: str, stage: str = "Production", cfg: dict | None = None) -> str:
    """
    Transition the model version associated with `run_id` to `stage`.

    Steps:
      1. Find the model version linked to this run.
      2. Archive any existing version already in that stage.
      3. Transition the new version to `stage`.

    Parameters
    ----------
    run_id : str
        The MLflow run ID whose model we want to promote.
    stage : str
        Target stage: "Staging" or "Production".

    Returns
    -------
    str
        The version number promoted.
    """
    client, model_name = _get_client(cfg)

    # Find version for this run
    versions = client.search_model_versions(f"name='{model_name}'")
    target = next((v for v in versions if v.run_id == run_id), None)

    if target is None:
        raise ValueError(
            f"No registered version found for run_id='{run_id}'. "
            "Ensure the model was logged with mlflow.sklearn.log_model() "
            "and registered_model_name was set."
        )

    # Archive anything already in this stage
    for v in versions:
        if v.current_stage == stage and v.version != target.version:
            logger.info(f"Archiving previous {stage} version v{v.version}")
            client.transition_model_version_stage(
                name    = model_name,
                version = v.version,
                stage   = "Archived",
            )

    # Promote
    client.transition_model_version_stage(
        name    = model_name,
        version = target.version,
        stage   = stage,
    )
    logger.info(f"Promoted v{target.version} (run={run_id[:8]}…) → {stage}")
    return target.version


def rollback(cfg: dict | None = None) -> bool:
    """
    Emergency rollback: archive current Production, promote latest Staging.

    Returns
    -------
    bool
        True if rollback succeeded, False if no Staging version exists.
    """
    client, model_name = _get_client(cfg)
    versions = client.search_model_versions(f"name='{model_name}'")

    production = next((v for v in versions if v.current_stage == "Production"), None)
    staging    = next((v for v in versions if v.current_stage == "Staging"),    None)

    if staging is None:
        logger.warning("No Staging version found. Cannot rollback.")
        return False

    if production:
        logger.info(f"Archiving Production v{production.version}")
        client.transition_model_version_stage(
            name=model_name, version=production.version, stage="Archived"
        )

    client.transition_model_version_stage(
        name=model_name, version=staging.version, stage="Production"
    )
    logger.info(f"Rollback complete: v{staging.version} is now Production")
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MLflow model registry operations.")
    parser.add_argument("--list",     action="store_true",  help="List all registered versions")
    parser.add_argument("--promote",  action="store_true",  help="Promote a run to a stage")
    parser.add_argument("--run-id",   type=str,             help="Run ID to promote")
    parser.add_argument("--stage",    type=str, default="Production",
                        choices=["Staging", "Production"],
                        help="Target stage (default: Production)")
    parser.add_argument("--rollback", action="store_true",  help="Rollback Production to Staging")
    parser.add_argument("--config",   type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.list:
        versions = list_versions(cfg)
        if not versions:
            print("No registered versions found.")
        for v in versions:
            print(f"  v{v['version']} | {v['stage']:12s} | run={v['run_id'][:12]}…")

    elif args.promote:
        if not args.run_id:
            parser.error("--promote requires --run-id")
        version = promote(args.run_id, stage=args.stage, cfg=cfg)
        print(f"[registry] v{version} promoted to {args.stage}")

    elif args.rollback:
        success = rollback(cfg)
        print("[registry] Rollback", "succeeded." if success else "FAILED (no Staging version).")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
