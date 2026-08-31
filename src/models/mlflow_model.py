from pathlib import Path

import mlflow
import torch

from src.models.anomaly_detector import AnomalyDetector


class MVTecAnomalyModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.detector = AnomalyDetector.load(
            context.artifacts["detector"],
            device=device,
        )

    def predict(
        self,
        context,
        model_input,
        params=None,
    ):
        """
        model_input is expected to contain image tensors.
        """

        images = torch.tensor(
            model_input,
            dtype=torch.float32,
        )

        scores, predictions = self.detector.predict(
            images
        )

        return {
            "scores": scores.detach().cpu().numpy(),
            "predictions": predictions.detach().cpu().numpy(),
        }