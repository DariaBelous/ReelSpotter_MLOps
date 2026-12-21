# ReelSpotter

ReelSpotter — Telegram-бот, который помогает определить место съемки по фотографии или кадру из видео. Этот проект посвящен ответам пользователей на догадки бота. Задача модели — распознать сразу несколько намерений в одном сообщении.

Допустим, бот предложил Лиссабон и получил такой ответ.

> Нет, посмотри на вывеску. Мне кажется, это Порту.

Модель возвращает три метки. Пользователь отвергает догадку бота (`NEGATIVE`), дает подсказку (`HINT`) и предлагает свой вариант (`HYPOTHESIS`).

Сервис получает только текст последнего сообщения, без фото и истории диалога. Он запускается отдельно от бота. Модель работает локально на CPU.

[Результаты и ошибки](artifacts/ReelSpotter_results.md) · [Правила разметки](eval/ReelSpotter_annotation.md) · [Паспорт проекта](project_passport.md)

## Запуск на своем компьютере

Нужны Python 3.10 и интернет для установки пакетов. Команды для macOS и Linux выполняются из корня проекта. [Обучающие данные](data/ReelSpotter_train_v2.jsonl) и [проверочные примеры](eval/ReelSpotter_eval_v1.jsonl) уже в репозитории.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python train.py
python -m pytest -q
python -m uvicorn app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Для проекта выбран **вариант В** — локальный классификатор текста на scikit-learn.

`train.py` обучает две модели, сохраняет их в `models/` и сравнивает на одних примерах. При запуске FastAPI проверяет качество выбранного файла. По умолчанию загружается `candidate` (LinearSVC).

На основном наборе LinearSVC верно разобрала 17 из 18 сообщений, логистическая регрессия — 12 из 18. В двух пустых запросах обе версии вернули ошибку ввода. Команда `python train.py --compare-data` отдельно показывает, как изменились ответы LinearSVC после добавления 62 учебных фраз. Она сравнивает первые 300 строк и все 362 на основном и [дополнительном](eval/ReelSpotter_contrast_v1.jsonl) наборах без перезаписи моделей.

Откройте [форму для запросов](http://127.0.0.1:8000/docs) или выполните в другом терминале из той же папки следующие команды.

```bash
python3 smoke.py candidate
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -s http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"нет, глянь на флаг. по моему это Хорватия"}'
```

На последний запрос сервис ответил так.

```json
{
  "intents": ["NEGATIVE", "HINT", "HYPOTHESIS"],
  "version": "candidate-7ea0904f401d",
  "request_id": "cf19b4b5a0d44062b0e5f23784d7aff5"
}
```

`/health` возвращает `{"status":"ok"}`. В `/version` к имени модели добавлены первые 12 символов SHA-256 ее файла. После переобучения хеш может измениться при тех же прогнозах.

`/predict` принимает одно поле `text`, от 1 до 500 символов без пробелов по краям. Если текст пустой, тип неверный или передано лишнее поле, сервис вернет 422 до вызова модели. При сбое модели вернется 500. В обоих случаях ответ содержит `detail` и `request_id`. По этому идентификатору можно найти запрос в терминале Uvicorn.

## Проверка выпуска

Остановите сервер сочетанием Ctrl+C. Дальнейшие команды выполняются в активной `.venv`.

Для [проверки на переобучение](artifacts/ReelSpotter_results.md#проверка-на-переобучение) выполните `python train.py --cross-validate`. Команда сравнивает девять настроек LinearSVC на одних и тех же разбиениях учебных данных. Модели и отчеты не перезаписываются. При выбранном `C=1` средний micro-F1 на отложенных частях составил 0,778.

```bash
python release.py baseline
python release.py candidate
python monitor.py
head -n 3 artifacts/requests.jsonl
```

Для выпуска нужны micro-F1 от 0,75 и два отказа на пустом вводе. Команда `python release.py candidate --degraded` поднимает порог отдельной метки до 2,0 в памяти. Ожидается код выхода 1. Файл модели останется прежним.

`monitor.py` проверяет 22 запроса через FastAPI TestClient и сохраняет [лог](artifacts/requests.jsonl) и [сводку](artifacts/monitoring.json). Сводка показывает время обработки внутри сервиса, без сетевой задержки.

## Эксперименты в MLflow

```bash
python -m pip install -r requirements.txt
export MLFLOW_DISABLE_TELEMETRY=true
python pipeline.py
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050
```

В [MLflow](http://127.0.0.1:5050) откройте эксперимент `ReelSpotter`. В Models у `reelspotter-intents@champion` сверьте Run ID с полем `registry.run_id` в [отчете](artifacts/mlflow.json). Каждый запуск создает новые ID и обновляет локальные отчеты. Для сравнения с сохраненным выпуском используйте [метрики](artifacts/metrics.json) и [прогнозы](artifacts/predictions.jsonl).

## Повтор через Airflow

Остановите интерфейс MLflow. Airflow устанавливается отдельно и вызывает шаги `pipeline.py` через Python из основной `.venv`.

```bash
python3.10 -m venv .venv-airflow
.venv-airflow/bin/python -m pip install -r requirements-airflow.txt
export MLFLOW_DISABLE_TELEMETRY=true
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
.venv-airflow/bin/python -m airflow db migrate
.venv-airflow/bin/python check_airflow.py
```

DAG `reelspotter` проверяет данные, обучает обе модели, выбирает лучшую из прошедших проверку и регистрирует ее. В [трех запусках](artifacts/airflow.json) ожидается один сбой. Во втором запуске `validate` блокирует выпуск. Третий должен повторить прогнозы первого.

## Docker и откат

Нужны работающий Docker Engine, свободный порт 8000 и оба файла из `models/`.

```bash
docker build -t reelspotter:1.0 .
docker run --rm -d --name reelspotter-api -p 127.0.0.1:8000:8000 \
  --cpus=1 --memory=512m -e MODEL_VARIANT=candidate reelspotter:1.0
python3 smoke.py candidate
docker logs reelspotter-api
```

Для отката запустите тот же образ с базовой моделью.

```bash
docker stop reelspotter-api
docker run --rm -d --name reelspotter-api -p 127.0.0.1:8000:8000 \
  --cpus=1 --memory=512m -e MODEL_VARIANT=baseline reelspotter:1.0
python3 smoke.py baseline
docker stop reelspotter-api
```

Для повторного выпуска верните `candidate`. При изменении моделей пересоберите образ. Команда `smoke.py` сверяет версию в ответе с хешем локального файла модели.

В [журнале переключений](artifacts/release.json) в `steps` записана локальная проверка через Uvicorn на данных v2. В `previous_docker_check` сохранен прошлый запуск контейнера на v1. Для v2 в [GitHub Actions](https://github.com/DariaBelous/ReelSpotter_MLOps/actions/runs/50789300314) успешно прошли сборка Docker-образа и три проверки API в контейнере — с базовой моделью, с LinearSVC и после отката к базовой модели.

Без Docker скопируйте `.env.example` в `.env`, укажите `MODEL_VARIANT=baseline`, перезапустите Uvicorn и выполните `python3 smoke.py baseline`. [Пример переключения версий](artifacts/release.json).

## Если проверка не проходит

[GitHub Actions](.github/workflows/ci.yml) запускается при push и pull request, если в репозитории включены Actions. В разделе Actions откройте ReelSpotter → test. Шаг «Проверка качества» должен пропустить обе модели и заблокировать ухудшенную. В шаге «Выпуск и откат» должны пройти три проверки контейнера подряд.

| Проблема | Что сделать |
|---|---|
| Не найден файл модели | Выполните `python train.py`. |
| Версия не совпадает | После обучения перезапустите Uvicorn или пересоберите образ. |
| Порт 8000 занят | Остановите предыдущий запуск или укажите другой порт и для сервера, и для `smoke.py --port`. |
| Docker не отвечает | На Mac запустите Docker Desktop и проверьте, что `docker version` выводит раздел Server. |
| Airflow не видит MLflow | Проверьте установку `requirements.txt` в основной `.venv`. |
