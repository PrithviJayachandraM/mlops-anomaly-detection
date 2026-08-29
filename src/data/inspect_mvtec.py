import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

DATASET_ROOT = Path(
    os.environ["MVTEC_DATA_DIR"]
)
CATEGORY = "bottle"


def inspect_dataset():
    category_path = DATASET_ROOT / CATEGORY

    train_good = category_path / "train" / "good"
    test_path = category_path / "test"

    print(f"Dataset: {CATEGORY}")
    print(f"Location: {category_path}")
    print()

    print("Training:")
    print(f"  Good images: {len(list(train_good.glob('*.png')))}")
    print()

    print("Test:")
    for defect_type in sorted(test_path.iterdir()):
        if defect_type.is_dir():
            count = len(list(defect_type.glob("*.png")))
            print(f"  {defect_type.name}: {count}")


if __name__ == "__main__":
    inspect_dataset()