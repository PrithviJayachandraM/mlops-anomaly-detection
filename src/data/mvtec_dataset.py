import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from src.config import load_config

load_dotenv()

DATASET_ROOT = Path(os.environ["MVTEC_DATA_DIR"])
CATEGORY = "bottle"


class MVTecGoodDataset(Dataset):
    def __init__(self, root: Path, category: str = "bottle",image_size: int = 224):
        self.image_dir = root / category / "train" / "good"

        self.image_paths = sorted(
            self.image_dir.glob("*.png")
        )

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        return image



if __name__ == "__main__":
    dataset = MVTecGoodDataset(
        root=DATASET_ROOT,
        category=CATEGORY,
    )

    train_size = int(0.8 * len(dataset))
    validation_size = len(dataset) - train_size

    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=16,
        shuffle=False,
    )

    batch = next(iter(train_loader))

    print("CPU batch shape:", batch.shape)
    print("CPU batch device:", batch.device)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    batch = batch.to(device)

    torch.cuda.synchronize() if device.type == "cuda" else None

    print("Selected device:", device)
    print("GPU batch device:", batch.device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory allocated:",
            round(torch.cuda.memory_allocated() / 1024**2, 2),
            "MB",
        )