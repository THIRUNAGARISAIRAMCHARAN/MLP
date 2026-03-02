import os
import json
import joblib
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


RANDOM_STATE: int = 42


def ensure_directories() -> None:
    """
    Ensure that required project directories exist.
    """
    for folder in ["data", "models", "outputs", "processed"]:
        os.makedirs(folder, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    """
    Load a CSV file with basic logging.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """
    ensure_directories()
    print(f"[load_data] Loading CSV from: {path}")
    df = pd.read_csv(path)
    print(f"[load_data] Shape: {df.shape}")
    return df


def save_model(model: Any, name: str) -> str:
    """
    Save a trained model to the ./models/ directory using joblib.

    Parameters
    ----------
    model : Any
        Fitted model object to save.
    name : str
        Base file name (without extension).

    Returns
    -------
    str
        Path to the saved model file.
    """
    ensure_directories()
    model_path = os.path.join("models", f"{name}.pkl")
    print(f"[save_model] Saving model to: {model_path}")
    joblib.dump(model, model_path)
    return model_path


def load_model(name: str) -> Any:
    """
    Load a model from the ./models/ directory.

    Parameters
    ----------
    name : str
        Base file name (with or without .pkl extension).

    Returns
    -------
    Any
        Loaded model object.
    """
    ensure_directories()
    if not name.endswith(".pkl"):
        name = f"{name}.pkl"
    model_path = os.path.join("models", name)
    print(f"[load_model] Loading model from: {model_path}")
    model = joblib.load(model_path)
    return model


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    labels: Optional[np.ndarray] = None,
) -> None:
    """
    Plot a styled confusion matrix heatmap.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels.
    y_pred : np.ndarray
        Predicted labels.
    title : str, optional
        Plot title, by default "Confusion Matrix".
    labels : Optional[np.ndarray], optional
        Optional ordered list/array of label names, by default None.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def evaluate_model(
    model: Any,
    X: Any,
    y: np.ndarray,
    model_name: str,
    average: str = "macro",
    labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluate a model and return standard classification metrics.

    Parameters
    ----------
    model : Any
        Fitted model with a predict method.
    X : Any
        Feature matrix.
    y : np.ndarray
        True labels.
    model_name : str
        Name of the model (for reporting).
    average : str, optional
        F1 averaging strategy, by default "macro".
    labels : Optional[np.ndarray], optional
        Optional ordered list/array of label names, by default None.

    Returns
    -------
    Dict[str, Any]
        Dictionary with accuracy, macro F1, report text, and confusion matrix.
    """
    print(f"[evaluate_model] Evaluating model: {model_name}")
    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    macro_f1 = f1_score(y, y_pred, average=average)
    report = classification_report(y, y_pred)

    print(f"[evaluate_model] Accuracy: {acc:.4f}")
    print(f"[evaluate_model] Macro F1: {macro_f1:.4f}")
    print("[evaluate_model] Classification report:")
    print(report)

    plot_confusion_matrix(y, y_pred, title=f"{model_name} - Confusion Matrix", labels=labels)

    return {
        "model_name": model_name,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "classification_report": report,
    }


def leaderboard_entry(
    model_name: str,
    accuracy: float,
    macro_f1: float,
    milestone: str,
    extra_info: Optional[Dict[str, Any]] = None,
    leaderboard_path: str = os.path.join("outputs", "leaderboard.csv"),
) -> None:
    """
    Append a model result entry to the global leaderboard CSV.

    Parameters
    ----------
    model_name : str
        Name of the model.
    accuracy : float
        Accuracy score.
    macro_f1 : float
        Macro F1 score.
    milestone : str
        Milestone identifier (e.g., "M2", "M3").
    extra_info : Optional[Dict[str, Any]], optional
        Optional dictionary with additional metadata, by default None.
    leaderboard_path : str, optional
        Path to the leaderboard CSV file, by default "./outputs/leaderboard.csv".
    """
    ensure_directories()

    row: Dict[str, Any] = {
        "model_name": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "milestone": milestone,
    }

    if extra_info is not None:
        for key, value in extra_info.items():
            if isinstance(value, (dict, list)):
                row[key] = json.dumps(value)
            else:
                row[key] = value

    df_row = pd.DataFrame([row])

    if os.path.exists(leaderboard_path):
        existing = pd.read_csv(leaderboard_path)
        combined = pd.concat([existing, df_row], ignore_index=True)
        combined.to_csv(leaderboard_path, index=False)
    else:
        df_row.to_csv(leaderboard_path, index=False)

    print(f"[leaderboard_entry] Appended results for '{model_name}' to {leaderboard_path}")

