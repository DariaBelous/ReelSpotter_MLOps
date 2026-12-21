FROM python:3.10-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    MODEL_VARIANT=candidate

COPY requirements.txt requirements-api.txt ./
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN python -m pip install --no-cache-dir -r requirements-api.txt

COPY app.py release.py train.py evaluation.py intents.py ./
COPY eval/ReelSpotter_eval_v1.jsonl ./eval/
COPY models/baseline.joblib models/candidate.joblib ./models/
USER 10001:10001
RUN python release.py baseline && python release.py candidate

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
