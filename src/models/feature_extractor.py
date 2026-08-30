import torch
from torchvision.models import ResNet18_Weights, resnet18


class ResNetFeatureExtractor:
    def __init__(self, device: torch.device):
        self.device = device

        weights = ResNet18_Weights.DEFAULT

        model = resnet18(weights=weights)

        # Remove the final classification layer.
        self.model = torch.nn.Sequential(
            *list(model.children())[:-1]
        )

        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)

        features = self.model(images)

        # [batch, 512, 1, 1] -> [batch, 512]
        features = features.flatten(start_dim=1)

        return features


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    extractor = ResNetFeatureExtractor(device)

    dummy_images = torch.randn(
        16, 3, 224, 224
    )

    features = extractor.extract(dummy_images)

    print("Device:", device)
    print("Input shape:", dummy_images.shape)
    print("Feature shape:", features.shape)