"""Проверка того же файла модели, который загружает API."""

import argparse
import hashlib
from io import BytesIO

import joblib

from evaluation import evaluate
from train import EVAL, MODELS, THRESHOLDS, read_rows


def load_model(variant):
    if variant not in THRESHOLDS:
        raise ValueError("MODEL_VARIANT должен быть baseline или candidate")
    data = (MODELS / f"{variant}.joblib").read_bytes()
    version = variant + "-" + hashlib.sha256(data).hexdigest()[:12]
    return joblib.load(BytesIO(data)), version


def check_model(model, version):
    metrics, _ = evaluate(model, read_rows(EVAL))
    result = (f"{version}: micro-F1 {metrics['micro_f1']:.3f}, "
              f"отклонено пустых запросов {metrics['rejected']}/{metrics['invalid_count']}")
    if not metrics["passed"]:
        raise ValueError(f"Выпуск заблокирован. {result}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=THRESHOLDS)
    parser.add_argument("--degraded", action="store_true", help="Проверить отказ при пороге 2.0")
    args = parser.parse_args()
    model, version = load_model(args.variant)
    if args.degraded:
        model["threshold"] = 2.0
        version += "-degraded"
    try:
        print(check_model(model, version))
    except ValueError as error:
        raise SystemExit(str(error))
