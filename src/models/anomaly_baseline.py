import os
from pathlib import Path

import mlflow

import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader, random_split
from mlflow import MlflowClient


from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from collections import defaultdict


from src.data.mvtec_dataset import MVTecGoodDataset
from src.models.feature_extractor import ResNetFeatureExtractor
from src.data.mvtec_test_dataset import MVTecTestDataset
from src.config import load_config
from src.models.anomaly_detector import AnomalyDetector
from src.models.mlflow_model import MVTecAnomalyModel


load_dotenv()

DATASET_ROOT = Path(os.environ["MVTEC_DATA_DIR"])


def create_dataloaders(
    category: str,
    image_size: int,
    batch_size: int,
    validation_split: float,
    seed: int,
):
    dataset = MVTecGoodDataset(
        root=DATASET_ROOT,
        category=category,
        image_size=image_size,
    )

    train_size = int(
        (1 - validation_split) * len(dataset)
    )

    validation_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(seed)

    train_size = int(0.8 * len(dataset))
    validation_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(42)

    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=generator,
)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, validation_loader


def extract_features(
    loader: DataLoader,
    extractor: ResNetFeatureExtractor,
) -> torch.Tensor:

    all_features = []

    for batch in loader:
        features = extractor.extract(batch)
        all_features.append(features.cpu())

    return torch.cat(all_features, dim=0)

def calculate_center(features: torch.Tensor) -> torch.Tensor:
    return features.mean(dim=0)

def calculate_anomaly_scores(
    features: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    return torch.linalg.vector_norm(
        features - center,
        dim=1,
    )

def evaluate_test_set(
    dataset,
    extractor,
    center,
    batch_size: int,
):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    results = []

    for images, defect_types, paths in loader:
        features = extractor.extract(images)

        scores = calculate_anomaly_scores(
            features.cpu(),
            center,
        )

        for defect_type, path, score in zip(
            defect_types,
            paths,
            scores,
        ):
            results.append({
                "path": path,
                "actual_type": defect_type,
                "score": score.item(),
            })

    return results

def calculate_threshold(
    validation_scores: torch.Tensor,
    percentile: float = 95.0,
) -> float:
    return torch.quantile(
        validation_scores,
        percentile / 100.0,
    ).item()

def predict_anomaly(
    scores: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    return scores >= threshold

def main():
    config = load_config(
        "configs/baseline.yaml"
    )

    category = config["dataset"]["category"]

    image_size = config["data"]["image_size"]
    batch_size = config["data"]["batch_size"]
    validation_split = config["data"]["validation_split"]
    seed = config["data"]["seed"]

    threshold_percentile = config["anomaly"][
        "threshold_percentile"
    ]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Category:", category)
    print("Image size:", image_size)
    print("Batch size:", batch_size)
    print("Seed:", seed)

    # Tell MLflow which experiment this run belongs to.
    mlflow.set_experiment("mvtec_bottle_anomaly")

    # Everything inside this block belongs to ONE MLflow run.
    with mlflow.start_run():

        # -------------------------------------------------
        # 1. Log experiment configuration
        # -------------------------------------------------

        mlflow.log_params({
            "model": config["model"]["name"],
            "category": category,
            "image_size": image_size,
            "batch_size": batch_size,
            "validation_split": validation_split,
            "seed": seed,
            "distance": config["anomaly"]["distance"],
            "threshold_percentile": threshold_percentile,
        })

        # -------------------------------------------------
        # 2. Prepare data
        # -------------------------------------------------

        train_loader, validation_loader = create_dataloaders(
            category=category,
            image_size=image_size,
            batch_size=batch_size,
            validation_split=validation_split,
            seed=seed,
        )

        # -------------------------------------------------
        # 3. Create model / feature extractor
        # -------------------------------------------------

        extractor = ResNetFeatureExtractor(device)

        # -------------------------------------------------
        # 4. Extract training and validation features
        # -------------------------------------------------

        train_features = extract_features(
            train_loader,
            extractor,
        )

        validation_features = extract_features(
            validation_loader,
            extractor,
        )

        print(
            "Training features:",
            train_features.shape,
        )

        print(
            "Validation features:",
            validation_features.shape,
        )

        # -------------------------------------------------
        # 5. Build normality center
        # -------------------------------------------------

        center = calculate_center(
            train_features
        )

        # -------------------------------------------------
        # 6. Calculate validation anomaly scores
        # -------------------------------------------------

        validation_scores = calculate_anomaly_scores(
            validation_features,
            center,
        )

        threshold = calculate_threshold(
            validation_scores,
            percentile=threshold_percentile,
        )

        print(
            "Threshold:",
            threshold,
        )

        print(
            "Normal center shape:",
            center.shape,
        )

        print(
            "Validation scores shape:",
            validation_scores.shape,
        )

        print(
            "Validation score minimum:",
            validation_scores.min().item(),
        )

        print(
            "Validation score maximum:",
            validation_scores.max().item(),
        )

        print(
            "Validation score mean:",
            validation_scores.mean().item(),
        )

        # -------------------------------------------------
        # 7. Evaluate test set
        # -------------------------------------------------

        test_dataset = MVTecTestDataset(
            root=DATASET_ROOT,
            category=category,
        )

        detector = AnomalyDetector(
            feature_extractor=extractor,
            center=center,
            threshold=threshold,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
        )

        sample_images, _, _ = next(iter(test_loader))

        scores, predictions = detector.predict(
            sample_images
        )

        model_path = "models/baseline/detector.pt"

        detector.save(
            model_path,
            image_size=image_size,
        )

        mlflow.log_artifact(
            model_path,
            artifact_path="model",
        )

        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=MVTecAnomalyModel(),
            artifacts={
                "detector": model_path,
            },
            registered_model_name="bottle-anomaly",
        )

        print()
        print("MLflow model logged:")
        print(model_info.model_uri)

        client = MlflowClient()

        client.set_registered_model_alias(
            name="bottle-anomaly",
            alias="champion",
            version=model_info.registered_model_version,
        )

        print("Alias:")
        print("bottle-anomaly@champion")

        loaded_detector = AnomalyDetector.load(
            model_path,
            device,
        )

        original_scores, original_predictions = (
            detector.predict(sample_images)
        )

        loaded_scores, loaded_predictions = (
            loaded_detector.predict(sample_images)
        )

        print()
        print("Save / Load Test")
        print("----------------")
        print(
            "Predictions identical:",
            torch.equal(
                original_predictions,
                loaded_predictions,
            ),
        )

        print(
            "Scores identical:",
            torch.allclose(
                original_scores,
                loaded_scores,
            ),
        )

        print()
        print("Detector test")
        print("-------------")
        print("Scores:", scores)
        print("Predictions:", predictions)        

        test_results = evaluate_test_set(
            test_dataset,
            extractor,
            center,
            batch_size,
        )

        test_scores = torch.tensor(
            [result["score"] for result in test_results]
        )

        y_true = torch.tensor([
            0 if result["actual_type"] == "good" else 1
            for result in test_results
        ])

        y_pred = predict_anomaly(
            test_scores,
            threshold,
        ).to(torch.int64)

        # -------------------------------------------------
        # 8. Calculate metrics
        # -------------------------------------------------

        tn, fp, fn, tp = confusion_matrix(
            y_true.numpy(),
            y_pred.numpy(),
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            y_true.numpy(),
            y_pred.numpy(),
            zero_division=0,
        )

        recall = recall_score(
            y_true.numpy(),
            y_pred.numpy(),
            zero_division=0,
        )

        f1 = f1_score(
            y_true.numpy(),
            y_pred.numpy(),
            zero_division=0,
        )

        print()
        print("Evaluation")
        print("----------")

        print(f"TN: {tn}")
        print(f"FP: {fp}")
        print(f"FN: {fn}")
        print(f"TP: {tp}")

        print()
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 score:  {f1:.4f}")

        print()
        print("Confusion matrix:")

        print(
            confusion_matrix(
                y_true.numpy(),
                y_pred.numpy(),
                labels=[0, 1],
            )
        )

        # -------------------------------------------------
        # 9. Log metrics to MLflow
        # -------------------------------------------------

        mlflow.log_metrics({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "threshold": threshold,
        })

        # -------------------------------------------------
        # 10. Save experiment configuration as artifact
        # -------------------------------------------------

        mlflow.log_artifact(
            "configs/baseline.yaml",
            artifact_path="config",
        )

        print()
        print("MLflow run completed.")

if __name__ == "__main__":
    main()