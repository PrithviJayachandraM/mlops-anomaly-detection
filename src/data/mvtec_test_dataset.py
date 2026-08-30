import os
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


load_dotenv()

DATASET_ROOT = Path(os.environ["MVTEC_DATA_DIR"])


class MVTecTestDataset(Dataset):
    def __init__(
        self,
        root: Path,
        category: str = "bottle",
    ):
        self.category_path = root / category
        self.image_paths = []

        test_path = self.category_path / "test"

        for defect_type in sorted(test_path.iterdir()):
            if not defect_type.is_dir():
                continue

            for image_path in sorted(
                defect_type.glob("*.png")
            ):
                self.image_paths.append(
                    (image_path, defect_type.name)
                )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path, defect_type = self.image_paths[index]

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        return image, defect_type, str(image_path)


if __name__ == "__main__":
    dataset = MVTecTestDataset(
        root=DATASET_ROOT,
    )

    print("Test images:", len(dataset))

    image, defect_type, path = dataset[0]

    print("Image shape:", image.shape)
    print("Defect type:", defect_type)
    print("Path:", path)