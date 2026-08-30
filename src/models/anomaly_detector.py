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

        scores = torch.linalg.vector_norm(
            features.cpu() - self.center,
            dim=1,
        )

        predictions = scores >= self.threshold

        return scores, predictions