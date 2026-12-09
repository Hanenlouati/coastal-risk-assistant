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
    """Nested dict -> {"a.b": number}; MLflow metric names allow only letters, digits and _ - . / space."""
    import re
    out = {}
    for k, v in d.items():
        k = re.sub(r"[^\w\-. /]", "_", str(k))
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
                           "embedder": EMBEDDER, "questions_test": agent["test"]["questions"],
                           "questions_validation": agent["validation"]["questions"],
                           **{f"rrf.{k}": v for k, v in TUNED.items()}})
        mlflow.log_metrics(flat({k: v for k, v in agent.items() if isinstance(v, dict)}))
        mlflow.log_artifact(str(ROOT / "results" / "agent_eval.json"))

    tuning_path = ROOT / "results" / "hybrid_tuning.json"
    if tuning_path.exists():
        with mlflow.start_run(run_name="v3-hybrid-tuning"):
            mlflow.log_params({"stage": "v3 hybrid search", **{f"rrf.{k}": v for k, v in TUNED.items()}})
            mlflow.log_metrics(flat(json.loads(tuning_path.read_text())))
            mlflow.log_artifact(str(tuning_path))
    for name, file, params in (
            ("v3-title-boost", "boost_tuning.json", {"space": "doc_title boost 0-2"}),
            ("v3-weighted-sum-vs-rrf", "weighted_sum_tuning.json", {"fusion": "alpha*vector + (1-alpha)*keyword"}),
            ("v3-question-answer-boost", "qa_boost_tuning.json", {"index": "text + doc2query questions field"})):
        path = ROOT / "results" / file
        if path.exists():
            data = json.loads(path.read_text())
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"stage": "v3 retrieval tuning", **params,
                                   **{k: v for k, v in data.items() if isinstance(v, int | float | str)}})
                mlflow.log_metrics(flat({k: v for k, v in data.items() if isinstance(v, dict)}))
                mlflow.log_artifact(str(path))
    comparison_path = ROOT / "results" / "agent_comparison.json"
    if comparison_path.exists():
        for experiment, variants in json.loads(comparison_path.read_text()).items():
            for name, m in variants.items():
                if not isinstance(m, dict):
                    continue
                with mlflow.start_run(run_name=f"{experiment.split(' (')[0]}: {name}"):
                    mlflow.log_params({"stage": "v5 selection", "experiment": experiment, "variant": name})
                    mlflow.log_metrics(flat(m))
    print("logged to", mlflow.get_tracking_uri())


if __name__ == "__main__":
    main()
