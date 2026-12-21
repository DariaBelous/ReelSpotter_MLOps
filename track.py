"""Запись экспериментов и регистрация модели в MLflow."""

import hashlib
import platform
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

import mlflow
import sklearn
from mlflow import MlflowClient

from evaluation import MIN_F1
from intents import SEED
from train import EVAL, FOLDS, ROOT, TRAIN

EXPERIMENT = "ReelSpotter"
REGISTRY = "reelspotter-intents"
FEATURES = {"baseline": "word_tfidf_v1", "candidate": "word_pairs_char_2_4_v1"}
CODE = [
    "train.py", "evaluation.py", "intents.py", "track.py", "mlflow_model.py",
    "pipeline.py", "dags/reelspotter.py", "requirements.txt", "requirements-airflow.txt",
]


def versions():
    digest = hashlib.sha256()
    for name in CODE:
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return {
        "code_sha256": digest.hexdigest(),
        "train_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(EVAL.read_bytes()).hexdigest(),
    }


def log_result(name, result, cases, size):
    metrics = result["metrics"]
    threshold = metrics["threshold"]
    classifier = result["classifier"]
    mlflow.log_params({
        "classifier": type(classifier).__name__,
        "features": FEATURES[name], "seed": SEED, "folds": FOLDS,
        "C": classifier.C, "class_weight": classifier.class_weight, "threshold": threshold,
        "min_micro_f1": MIN_F1, "train_size": size, "eval_size": len(cases),
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "mlflow": mlflow.__version__,
    })
    mlflow.set_tag("model_sha256", result["model_sha256"])
    mlflow.set_tag("quality", "passed" if metrics["passed"] else "blocked")
    mlflow.log_dict(result["validation"], "validation.json")
    mlflow.log_dict(metrics, "metrics.json")
    rows = [{"id": c["id"], "expected": c["labels"], **p}
            for c, p in zip(cases, result["predictions"])]
    mlflow.log_dict({"cases": rows}, "predictions.json")
    for filename in CODE:
        mlflow.log_artifact(str(ROOT / filename), artifact_path="source")

    info = mlflow.pyfunc.log_model(
        name=name,
        python_model=str(ROOT / "mlflow_model.py"),
        code_paths=[str(ROOT / "intents.py")],
        artifacts={"classifier": str(result["path"])},
        input_example=["нет, посмотри на вывеску"],
        pip_requirements=str(ROOT / "requirements.txt"),
    )
    scores = {k: v for k, v in metrics.items() if k not in ("threshold", "passed")}
    scores["cv_micro_f1"] = result["validation"][threshold]
    mlflow.log_metrics(scores, model_id=info.model_id)
    return info.model_uri


def register(name, entry, cases, predictions):
    version = mlflow.register_model(entry["model_uri"], REGISTRY, tags={"variant": name})
    if version.run_id != entry["run_id"]:
        raise RuntimeError("У версии модели другой run_id")
    uri = f"models:/{REGISTRY}/{version.version}"
    model = mlflow.pyfunc.load_model(uri)
    texts = [row["text"] for row in cases]
    if model.predict(texts) != predictions:
        raise RuntimeError("После загрузки из реестра изменились прогнозы")

    client = MlflowClient()
    request_id = str(uuid4())
    sample = next((r["text"] for r in cases if len(r["labels"] or []) > 1), texts[0])
    start = perf_counter()
    labels = model.predict([sample])[0]
    log = {
        "request_id": request_id, "run_id": version.run_id, "model": REGISTRY,
        "version": version.version, "time_utc": datetime.now(timezone.utc).isoformat(),
        "input_chars": len(sample), "labels": labels, "status": "ok",
        "latency_ms": round((perf_counter() - start) * 1000, 3),
    }
    client.log_dict(version.run_id, log, "request.json")
    client.set_registered_model_alias(REGISTRY, "champion", version.version)
    return {"name": REGISTRY, "version": version.version, "alias": "champion",
            "run_id": version.run_id, "checked_cases": len(cases), "request": log}


def configure():
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_registry_uri(mlflow.get_tracking_uri())
    return mlflow.set_experiment(EXPERIMENT)


if __name__ == "__main__":
    from pipeline import main

    main()
