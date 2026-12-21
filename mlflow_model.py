"""Модель в реестре возвращает те же списки интентов, что и при обучении."""

import joblib
import mlflow

from intents import predict


class ReelSpotter(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = joblib.load(context.artifacts["classifier"])

    def predict(self, context, model_input: list[str]):
        return [predict(self.model, text) for text in model_input]


mlflow.models.set_model(ReelSpotter())
