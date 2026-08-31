from pathlib import Path

import torch


class AnomalyDetector:
    def __init__(
        self,
        feature_extractor,
        center: torch.Tensor,
        threshold: float,
    ):
        self.feature_extractor = feature_extractor
        self.center = center
        self.threshold = threshold

    def predict(self, images: torch.Tensor):
        features = self.feature_extractor.extract(images)

        center = self.center.to(features.device)

        scores = torch.linalg.vector_norm(
            features - center,
            dim=1,
        )

        predictions = scores >= self.threshold

        return scores, predictions

    def save(
        self,
        path: str | Path,
        image_size: int = 224,
    ):
        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        state = {
            "model_name": "resnet18",
            "image_size": image_size,
            "feature_extractor": (
                self.feature_extractor.model.state_dict()
            ),
            "center": self.center,
            "threshold": self.threshold,
        }

        torch.save(state, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
    ):
        from src.models.feature_extractor import (
            ResNetFeatureExtractor,
        )

        state = torch.load(
            path,
            map_location=device,
        )

        feature_extractor = ResNetFeatureExtractor(
            device
        )

        feature_extractor.model.load_state_dict(
            state["feature_extractor"]
        )

        center = state["center"].to(device)

        threshold = state["threshold"]

        return cls(
            feature_extractor=feature_extractor,
            center=center,
            threshold=threshold,
        )