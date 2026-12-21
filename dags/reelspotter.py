"""Ручной выпуск классификатора ReelSpotter."""

import os
import subprocess
from pathlib import Path

from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG, get_current_context

ROOT = Path(__file__).resolve().parents[1]


def run_step():
    context = get_current_context()
    step = context["task"].task_id
    python = os.environ.get("REELSPOTTER_PYTHON", ROOT / ".venv/bin/python")
    command = [python, "pipeline.py", step, "--run-id", context["run_id"]]
    if step == "prepare" and context["dag_run"].conf.get("degraded") is True:
        command.append("--degraded")
    subprocess.run(command, cwd=ROOT, check=True)


with DAG("reelspotter", schedule=None, catchup=False, max_active_runs=1) as dag:
    prepare = PythonOperator(task_id="prepare", python_callable=run_step)
    evaluate = PythonOperator(task_id="evaluate", python_callable=run_step)
    validate = PythonOperator(task_id="validate", python_callable=run_step)
    publish = PythonOperator(task_id="publish", python_callable=run_step)

    prepare >> evaluate >> validate >> publish
