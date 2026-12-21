"""Замер на проверочных репликах через HTTP-интерфейс FastAPI."""

import json
import logging
from collections import Counter
from io import StringIO
from math import ceil
from statistics import median

from fastapi.testclient import TestClient

from app import MAX_LENGTH, create_app, logger
from train import EVAL, OUT, read_rows


def measure():
    cases = [({"text": row["text"]}, row["expected_status"]) for row in read_rows(EVAL)]
    cases.extend([
        ({"text": "а" * (MAX_LENGTH + 1)}, 422),
        ({"text": "проверь", "token": "private-value"}, 422),
    ])
    log = StringIO()
    handler = logging.StreamHandler(log)
    ids = []
    with TestClient(create_app()) as client:
        level = logger.level
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            for body, _ in cases:
                response = client.post("/predict", json=body)
                ids.append(response.json()["request_id"])
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
    rows = [json.loads(line) for line in log.getvalue().splitlines()]
    if ids != [r["request_id"] for r in rows] or len(set(ids)) != len(ids):
        raise RuntimeError("Идентификаторы в ответах и логе не совпали")
    for row, (_, expected) in zip(rows, cases):
        row["expected_status"] = expected
    return rows


def summary(rows):
    ok = [r for r in rows if r["status"] == 200]
    times = sorted(r["latency_ms"] for r in ok)
    return {
        "version": rows[0]["version"],
        "requests": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "unexpected_statuses": sum(r["status"] != r["expected_status"] for r in rows),
        "server_errors": sum(r["status"] >= 500 for r in rows),
        "input_chars": sum(r["input_chars"] for r in ok),
        "latency_median_ms": round(median(times), 3) if ok else None,
        "latency_p95_ms": times[ceil(0.95 * len(times)) - 1] if ok else None,
        "inference_median_ms": round(median(r["inference_ms"] for r in ok), 3) if ok else None,
        "cpu_total_ms": round(sum(r["cpu_ms"] for r in ok), 3),
    }


if __name__ == "__main__":
    rows = measure()
    stats = summary(rows)
    report = json.dumps(stats, indent=2)
    OUT.mkdir(exist_ok=True)
    with (OUT / "requests.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row), file=file)
    (OUT / "monitoring.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    if stats["unexpected_statuses"]:
        raise SystemExit("Статус ответа не совпал с ожидаемым. Проверьте requests.jsonl")
