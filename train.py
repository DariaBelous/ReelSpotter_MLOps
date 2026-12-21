"""Обучение и сравнение двух классификаторов ReelSpotter."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import MultiLabelBinarizer

from evaluation import MIN_F1, evaluate
from intents import INTENTS, LABELS, SEED, baseline, candidate, decode

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data/ReelSpotter_train_v2.jsonl"
EVAL = ROOT / "eval/ReelSpotter_eval_v1.jsonl"
CONTRAST = ROOT / "eval/ReelSpotter_contrast_v1.jsonl"
OUT = ROOT / "artifacts"
MODELS = ROOT / "models"
FOLDS = 5
THRESHOLDS = {
    "baseline": [0.0],
    "candidate": [-0.25, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05],
}


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def check_rows(train, cases):
    if any(row.get('category') == 'invalid' for row in train):
        raise ValueError("Пустой ввод проверяется отдельно от обучения")
    ids, texts = set(), {}
    for row in train + cases:
        key = row["id"]
        if key in ids:
            raise ValueError(f"Повторяется id {key}")
        ids.add(key)
        text = " ".join(row["text"].casefold().replace("ё", "е").split())
        if row.get("category") == "invalid":
            if text or row["labels"] is not None or row["expected_status"] != 422:
                raise ValueError(f"Проверь пример пустого ввода {key}")
            continue
        if not text:
            raise ValueError(f"Пустой текст в {key}")
        if text in texts:
            raise ValueError(f"Один текст в {texts[text]} и {key}")
        texts[text] = key
        labels = set(row["labels"])
        if (not labels or labels - set(LABELS) or len(labels) != len(row["labels"])
                or ("OTHER" in labels and len(labels) > 1)):
            raise ValueError(f"Проверь метки в {key}")


def prepare():
    train = read_rows(TRAIN)
    cases = read_rows(EVAL)
    check_rows(train, cases)
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    return train, cases


def fit_model(name, rows, thresholds, **settings):
    texts = [row["text"] for row in rows]
    encoder = MultiLabelBinarizer(classes=LABELS)
    y = encoder.fit_transform(row["labels"] for row in rows)
    # У примеров OTHER все семь целевых признаков равны нулю.
    target = y[:, :len(INTENTS)]
    pipeline = {"baseline": baseline, "candidate": candidate}[name](**settings)
    folds = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_predict(pipeline, texts, target, cv=folds, method="decision_function")
    validation = {}
    for cutoff in thresholds:
        pred = encoder.transform([decode(s, cutoff) for s in scores])
        validation[cutoff] = float(f1_score(y, pred, average="micro"))
    best = max(validation, key=validation.get)
    model = {"pipeline": pipeline.fit(texts, target), "threshold": best}
    return model, validation


def cross_validate(rows, **settings):
    """Каждая реплика один раз за повтор попадает во внешнюю проверку."""
    encoder = MultiLabelBinarizer(classes=LABELS)
    y = encoder.fit_transform(row["labels"] for row in rows)
    multiple = y.sum(axis=1) > 1
    texts = [row["text"] for row in rows]
    repeats = []
    for seed in range(SEED, SEED + 5):
        folds = KFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        predicted = np.zeros_like(y)
        train_scores = []
        for learn, test in folds.split(rows):
            # Словарь и порог подбираются заново, только по учебной части.
            model, _ = fit_model("candidate", [rows[i] for i in learn],
                                 THRESHOLDS["candidate"], **settings)
            scores = model["pipeline"].decision_function(texts)
            labels = encoder.transform([decode(s, model["threshold"]) for s in scores])
            predicted[test] = labels[test]
            train_scores.append(f1_score(y[learn], labels[learn], average="micro"))

        exact = (predicted == y).all(axis=1)
        repeats.append((np.mean(train_scores), f1_score(y, predicted, average="micro"),
                        exact.mean(), exact[multiple].mean()))
    return np.array(repeats)


def compare_settings(rows):
    variants = {f"C={c}": {"C": c} for c in (0.03, 0.1, 0.3, 1.0, 3.0)}
    variants.update({
        "min_df=2 для слов": {"word_min_df": 2},
        "min_df=2 для символов": {"char_min_df": 2},
        "min_df=2 для обоих": {"word_min_df": 2, "char_min_df": 2},
        "без пар слов": {"word_range": (1, 1)},
    })
    print("Вариант | F1 обучения | F1 проверки (мин–макс) | все метки | несколько намерений")
    for name, settings in variants.items():
        scores = cross_validate(rows, **settings)
        train_f1, test_f1, exact, multi = scores.mean(axis=0)
        lo, hi = scores[:, 1].min(), scores[:, 1].max()
        print(f"{name} | {train_f1:.3f} | {test_f1:.3f} ({lo:.3f}–{hi:.3f}) | "
              f"{exact:.1%} | {multi:.1%}", flush=True)


def run_one(name, rows, cases, model_dir=MODELS, thresholds=None):
    model, validation = fit_model(name, rows, thresholds or THRESHOLDS[name])
    metrics, predictions = evaluate(model, cases)
    path = model_dir / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    print(f"{name}: micro-F1 {metrics['micro_f1']:.3f}, "
          f"полных совпадений {metrics['exact_count']}/{metrics['valid_count']}")
    return {
        "metrics": {"threshold": model["threshold"], **metrics},
        "validation": validation,
        "predictions": predictions,
        "path": path,
        "classifier": model["pipeline"][-1].estimator,
    }


def save_results(train, cases, runs, output=OUT):
    summary = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "seed": SEED,
        "train_size": len(train),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (TRAIN, EVAL)},
        "min_micro_f1": MIN_F1,
        "cv_micro_f1_by_threshold": {n: r["validation"] for n, r in runs.items()},
        "eval": {n: r["metrics"] for n, r in runs.items()},
    }
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for i, case in enumerate(cases):
            row = case.copy()
            for name, result in runs.items():
                pred = result["predictions"][i]
                row[name] = pred["labels"]
                row[f"{name}_status"] = pred["status"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def compare_data(rows, cases):
    # В v2 первые 300 строк сохранены без изменений.
    extra = read_rows(CONTRAST)
    check_rows(rows, cases + extra)
    for version, sample in [("v1", rows[:300]), ("v2", rows)]:
        model, _ = fit_model("candidate", sample, THRESHOLDS["candidate"])
        print(f"{version}: {len(sample)} реплик, порог {model['threshold']}")
        for group, batch in [("eval", cases), ("contrast", extra)]:
            metrics, predictions = evaluate(model, batch)
            print(f"  {group}: {metrics['exact_count']}/{metrics['valid_count']}, "
                  f"micro-F1 {metrics['micro_f1']:.3f}")
            for row, result in zip(batch, predictions):
                if set(row["labels"] or []) != set(result["labels"] or []):
                    print(f"    {row['id']} {row['text']} → {result['labels']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-data", action="store_true",
                      help="Сравнить LinearSVC на v1 и v2 без записи моделей")
    mode.add_argument("--cross-validate", action="store_true",
                      help="Сравнить регуляризацию и признаки на учебных данных")
    args = parser.parse_args()
    if args.cross_validate:
        rows = read_rows(TRAIN)
        check_rows(rows, [])
        compare_settings(rows)
    elif args.compare_data:
        compare_data(*prepare())
    else:
        rows, cases = prepare()
        runs = {name: run_one(name, rows, cases) for name in THRESHOLDS}
        save_results(rows, cases, runs)
