"""Запросы к запущенному сервису. Нужен только Python и файлы моделей."""

import argparse
import hashlib
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(url, data=None):
    req = Request(url)
    if data is not None:
        req.add_header("Content-Type", "application/json")
        req.data = json.dumps(data).encode()
    try:
        with urlopen(req, timeout=3) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def smoke(variant, port):
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            if request(url + "/health") == (200, {"status": "ok"}):
                break
        except (URLError, ConnectionError, TimeoutError):
            pass
        sleep(0.5)
    else:
        raise RuntimeError("За 30 секунд сервис не ответил на /health")

    path = Path(__file__).parent / "models" / f"{variant}.joblib"
    expected = variant + "-" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    if request(url + "/version") != (200, {"version": expected}):
        raise RuntimeError(f"Ожидалась версия {expected}")

    status, body = request(url + "/predict", {"text": "давай теперь поищем другое место"})
    labels = ["NEW_PLACE"] if variant == "candidate" else ["POSITIVE", "NEW_PLACE"]
    if status != 200 or body["intents"] != labels or body["version"] != expected:
        raise RuntimeError("Не совпали версия или метки для контрольной реплики")
    invalid, error = request(url + "/predict", {"text": "  "})
    if invalid != 422 or not body["request_id"] or body["request_id"] == error["request_id"]:
        raise RuntimeError("Проверьте обработку пустого ввода и request_id")
    return {"health": "ok", "predict_status": status, **body, "empty_status": invalid}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("baseline", "candidate"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(json.dumps(smoke(args.variant, args.port)))
