"""Log the evaluation results to MLflow (local tracking store: mlflow.db, git-ignored).

One run per evaluation: the v3 hybrid-search tuning and the v4 agent evaluation, with their settings as
params, their scores as metrics and the full result JSON as an artifact.

    uv run python scripts/log_to_mlflow.py
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db      # http://localhost:5000
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastal.embeddings import EMBEDDER  # noqa: E402
from coastal.hybrid import TUNED  # noqa: E402


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = v
    return out


def main():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("coastal-risk-assistant")

    agent = json.loads((ROOT / "results" / "agent_eval.json").read_text())["summary"]
    with mlflow.start_run(run_name=f"v4-agent-{agent['model']}"):
        mlflow.log_params({"stage": "v4 agent", "model": agent["model"], "judge": agent["judge"],
                           "embedder": EMBEDDER, "questions": agent["questions"], **{f"rrf.{k}": v for k, v in TUNED.items()}})
        mlflow.log_metrics(flat({k: v for k, v in agent.items() if k not in ("questions",)}))
        mlflow.log_artifact(str(ROOT / "results" / "agent_eval.json"))

    tuning_path = ROOT / "results" / "hybrid_tuning.json"
    if tuning_path.exists():
        with mlflow.start_run(run_name="v3-hybrid-tuning"):
            mlflow.log_params({"stage": "v3 hybrid search", **{f"rrf.{k}": v for k, v in TUNED.items()}})
            mlflow.log_metrics(flat(json.loads(tuning_path.read_text())))
            mlflow.log_artifact(str(tuning_path))
    comparison_path = ROOT / "results" / "agent_comparison.json"
    if comparison_path.exists():
        for experiment, variants in json.loads(comparison_path.read_text()).items():
            for name, m in variants.items():
                with mlflow.start_run(run_name=f"{experiment.split(' (')[0]}: {name}"):
                    mlflow.log_params({"stage": "v5 selection", "experiment": experiment, "variant": name})
                    mlflow.log_metrics(flat({k: v for k, v in m.items() if k != "ci95"}))
    print("logged to", mlflow.get_tracking_uri())


if __name__ == "__main__":
    main()
