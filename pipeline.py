"""Шаги выпуска модели. У каждого запуска своя рабочая папка."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import mlflow

import track
import train
from evaluation import MIN_F1, passes_gate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare(folder, degraded):
    rows, cases = train.prepare()
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "inputs.json", {
        "train_size": len(rows), "eval_size": len(cases),
        "degraded": degraded, "versions": track.versions(),
    })


def evaluate(folder):
    inputs = read(folder / "inputs.json")
    if inputs["versions"] != track.versions():
        raise ValueError("После подготовки изменился код или данные")
    experiment = track.configure()
    rows, cases = train.prepare()
    tags = {**inputs["versions"], "pipeline_run": folder.name, "degraded": inputs["degraded"]}
    # Для проверки блокировки обеим моделям задаем слишком высокий порог метки.
    thresholds = [2.0] if inputs["degraded"] else None
    results, entries = {}, {}
    for name in train.THRESHOLDS:
        with mlflow.start_run(run_name=name, tags=tags) as run:
            result = train.run_one(name, rows, cases, folder, thresholds)
            result["model_sha256"] = hashlib.sha256(result["path"].read_bytes()).hexdigest()
            uri = track.log_result(name, result, cases, len(rows))
            results[name] = result
            entries[name] = {
                "run_id": run.info.run_id, "model_uri": uri,
                "model_sha256": result["model_sha256"], **result["metrics"],
            }
            commit = run.data.tags.get("mlflow.source.git.commit")
            if commit:
                entries[name]["git_commit"] = commit

    train.save_results(rows, cases, results, folder)
    write(folder / "scores.json", {
        "experiment": track.EXPERIMENT, "experiment_id": experiment.experiment_id,
        "versions": inputs["versions"], "runs": entries,
    })


def validate(folder):
    runs = read(folder / "scores.json")["runs"]
    passed = [name for name, result in runs.items() if passes_gate(result)]
    best = max(passed, key=lambda n: runs[n]["micro_f1"], default=None)
    write(folder / "decision.json", {
        "selected": best, "min_micro_f1": MIN_F1,
        "run_id": runs[best]["run_id"] if best else None,
    })
    if best is None:
        raise SystemExit("Ни одна модель не прошла проверку качества")
    print(f"Выбрана {best}, micro-F1 = {runs[best]['micro_f1']:.3f}")


def publish(folder):
    report = read(folder / "scores.json")
    decision = read(folder / "decision.json")
    name = decision["selected"]
    entry = report["runs"].get(name)
    if not entry or not passes_gate(entry) or decision["run_id"] != entry["run_id"]:
        raise SystemExit("Для этого запуска нет разрешения на выпуск")
    if report["versions"] != track.versions():
        raise SystemExit("После проверки изменились входные файлы")
    if (folder / "published.json").exists():
        print("Этот запуск уже опубликован")
        return

    for variant, run in report["runs"].items():
        model_path = folder / f"{variant}.joblib"
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != run["model_sha256"]:
            raise SystemExit(f"После обучения изменился файл {model_path.name}")
    cases = train.read_rows(train.EVAL)
    predictions = [r[name] for r in train.read_rows(folder / "predictions.jsonl")]
    track.configure()
    report["registry"] = track.register(name, entry, cases, predictions)
    for variant in report["runs"]:
        path = folder / f"{variant}.joblib"
        (train.MODELS / path.name).write_bytes(path.read_bytes())
    for filename in ["metrics.json", "predictions.jsonl"]:
        (train.OUT / filename).write_bytes((folder / filename).read_bytes())
    write(train.OUT / "mlflow.json", report)
    write(folder / "published.json", report["registry"])
    print(f"{track.REGISTRY}@champion, версия {report['registry']['version']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", default="all",
                        choices=["all", "prepare", "evaluate", "validate", "publish"])
    parser.add_argument("--run-id", default=uuid4().hex)
    parser.add_argument("--degraded", action="store_true")
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id == "..":
        parser.error("Нужен идентификатор запуска без пути")
    folder = train.ROOT / ".pipeline" / args.run_id
    if (folder / "published.json").exists() and args.step != "publish":
        raise SystemExit("Для нового запуска укажите другой run-id")
    if args.step in ("all", "prepare"):
        prepare(folder, args.degraded)
    for step in (evaluate, validate, publish):
        if args.step in ("all", step.__name__):
            step(folder)


if __name__ == "__main__":
    main()
