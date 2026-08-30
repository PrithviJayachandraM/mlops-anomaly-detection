import os
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image


load_dotenv()

DATASET_ROOT = Path(os.environ["MVTEC_DATA_DIR"])
CATEGORY = "bottle"

EXPECTED_TEST_TYPES = {
    "good",
    "broken_large",
    "broken_small",
    "contamination",
}


def validate_directory(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing directory: {path}")

    if not path.is_dir():
        raise NotADirectoryError(f"Expected directory: {path}")


def inspect_images(image_dir: Path) -> dict:
    images = list(image_dir.glob("*.png"))

    widths = set()
    heights = set()
    modes = set()
    corrupt_files = []

    for image_path in images:
        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                widths.add(image.width)
                heights.add(image.height)
                modes.add(image.mode)

        except Exception:
            corrupt_files.append(str(image_path))

    return {
        "count": len(images),
        "widths": widths,
        "heights": heights,
        "modes": modes,
        "corrupt_files": corrupt_files,
    }


def main():
    category_path = DATASET_ROOT / CATEGORY

    train_good = category_path / "train" / "good"
    test_path = category_path / "test"

    validate_directory(category_path)
    validate_directory(train_good)
    validate_directory(test_path)

    print(f"Dataset: {CATEGORY}")
    print(f"Root: {category_path}")
    print()

    print("Training / good:")
    result = inspect_images(train_good)
    print(f"  Images: {result['count']}")
    print(f"  Widths: {sorted(result['widths'])}")
    print(f"  Heights: {sorted(result['heights'])}")
    print(f"  Modes: {sorted(result['modes'])}")
    print(f"  Corrupt: {len(result['corrupt_files'])}")
    print()

    print("Test:")
    actual_test_types = {
        path.name
        for path in test_path.iterdir()
        if path.is_dir()
    }

    missing = EXPECTED_TEST_TYPES - actual_test_types

    if missing:
        raise RuntimeError(
            f"Missing test directories: {sorted(missing)}"
        )

    for defect_type in sorted(actual_test_types):
        image_dir = test_path / defect_type
        result = inspect_images(image_dir)

        print(f"  {defect_type}:")
        print(f"    Images: {result['count']}")
        print(f"    Widths: {sorted(result['widths'])}")
        print(f"    Heights: {sorted(result['heights'])}")
        print(f"    Modes: {sorted(result['modes'])}")
        print(f"    Corrupt: {len(result['corrupt_files'])}")


if __name__ == "__main__":
    main()