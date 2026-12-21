"""Локальная проверка DAG в Airflow. Сначала выпуск, затем отказ и повтор."""

import hashlib
import json
from pathlib import Path

import airflow

from dags.reelspotter import dag

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def release_files():
    files = [OUT / name for name in ("mlflow.json", "metrics.json", "predictions.jsonl")]
    files += list((ROOT / "models").glob("*.joblib"))
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.exists()}


def check(scenario):
    degraded = scenario == "degraded"
    before = release_files()
    run = dag.test(run_conf={"degraded": degraded})
    folder = ROOT / ".pipeline" / run.run_id
    states = {task.task_id: task.state for task in run.get_task_instances()}
    decision = read(folder / "decision.json")
    scores = read(folder / "scores.json")
    published = folder / "published.json"
    changed = before != release_files()

    if degraded:
        if (run.state != "failed" or states["validate"] != "failed"
                or states["publish"] != "upstream_failed" or published.exists()
                or decision["selected"] is not None or changed):
            raise RuntimeError("Ухудшенная версия не была корректно заблокирована")
    elif run.state != "success" or not published.exists() or not all(
        state == "success" for state in states.values()
    ):
        raise RuntimeError(f"Выпуск не завершился: {states}")

    current = read(OUT / "mlflow.json")["registry"]
    if not degraded and current["run_id"] != decision["run_id"]:
        raise RuntimeError("Опубликована другая модель")
    return {
        "scenario": scenario, "run_id": run.run_id, "state": run.state,
        "tasks": {task: states[task] for task in dag.task_ids},
        "versions": scores["versions"],
        "models": {name: {key: model[key] for key in ("run_id", "threshold", "micro_f1")}
                   for name, model in scores["runs"].items()},
        "selected": decision["selected"], "published": published.exists(),
        "release_files_changed": changed, "champion_version": current["version"],
        "champion_run_id": current["run_id"],
        "predictions_sha256": release_files()["predictions.jsonl"],
    }


if __name__ == "__main__":
    first, blocked, repeat = [check(s) for s in ("normal", "degraded", "repeat")]
    if (first["versions"] != repeat["versions"]
            or first["predictions_sha256"] != repeat["predictions_sha256"]
            or first["champion_run_id"] == repeat["champion_run_id"]
            or first["champion_run_id"] != blocked["champion_run_id"]):
        raise RuntimeError("Проверка повторного запуска не пройдена")
    report = {
        "airflow": airflow.__version__, "dag_id": dag.dag_id,
        "dependencies": {task.task_id: sorted(task.upstream_task_ids) for task in dag.tasks},
        "min_micro_f1": read(OUT / "metrics.json")["min_micro_f1"],
        "runs": [first, blocked, repeat],
    }
    (OUT / "airflow.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Три сценария проверены. Результаты в artifacts/airflow.json")
