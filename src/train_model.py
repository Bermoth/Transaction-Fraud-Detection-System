from pathlib import Path
import json
from pyexpat import model

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def main():
    # Create necessary directories if they don't exist
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the processed data
    X_train = pd.read_parquet(DATA_DIR / "X_train.parquet")
    X_val = pd.read_parquet(DATA_DIR / "X_val.parquet")
    X_test = pd.read_parquet(DATA_DIR / "X_test.parquet")

    y_train = pd.read_parquet(DATA_DIR / "y_train.parquet").iloc[:, 0]
    y_val = pd.read_parquet(DATA_DIR / "y_val.parquet").iloc[:, 0]
    y_test = pd.read_parquet(DATA_DIR / "y_test.parquet").iloc[:, 0]

    # Give fraud cases greater weight because they are much rarer (Managing imbalance)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()   # Around 600 normal transactions for every fraudulent one 
    # == XGBoost gives a fraudulant transaction 600 times more weight than a normal transaction

    model = XGBClassifier(
        n_estimators=2000,                  # Number of trees in the ensemble
        max_depth=5,                        # Maximum depth of each tree
        learning_rate=0.05,                 # Every tree contributes 5% to the final prediction (low value = stable but slow learning)
        subsample=0.8,                      # Each tree is formed using 80% of the data picked randomly
        colsample_bytree=0.8,               # Each tree is trained on 80% of the features (randomly sampled) to reduce overfitting
        objective="binary:logistic",        # Binary classification (0 or 1)
        eval_metric="aucpr",                # A metric used during the training process to evaluate the model's performance, great for imbalanced datasets
        early_stopping_rounds=50,           # Stop training if the model doesn't improve for 50 rounds
        scale_pos_weight=scale_pos_weight,  # fraud's weight (calculated before: 600 times more weight than a normal transaction)
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )

    print("Training XGBoost...")
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    # Select a decision threshold using validation data only
    val_probabilities = model.predict_proba(X_val)[:, 1]  # Get the probabilities of the positive class (fraud) for the validation set
    precision, recall, thresholds = precision_recall_curve(
        y_val, val_probabilities
    )
    best_iteration = int(model.best_iteration)
    print(f"Best iteration: {best_iteration} ({model.n_estimators} max)")

    # Maximize Recall while maintaining a minimum Precision of 90%
    min_precision = 0.90

    valid_indices = np.where(precision[:-1] >= min_precision)[0]

    if len(valid_indices) > 0:
      best_index = valid_indices[
          np.argmax(recall[:-1][valid_indices])
      ]

      threshold = float(thresholds[best_index])

      print(f"Selected threshold: {threshold:.4f}")
      print(f"Validation Precision: {precision[best_index]:.4f}")
      print(f"Validation Recall: {recall[best_index]:.4f}")

    else:
      raise ValueError(
        "No threshold satisfies the minimum precision requirement of 90%."
      )


    # Evaluate on the test set
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)

    average_precision = average_precision_score(   # Average Precision (== PR-AUC) 
        y_test, test_probabilities
    )
    roc_auc = roc_auc_score(y_test, test_probabilities)

    # Generate a classification report and confusion matrix for the test set
    report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Legitimate", "Fraud"],
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test, test_predictions, labels=[0, 1]
    )

    # Save the model, threshold, feature columns, and metrics
    joblib.dump(model, MODEL_DIR / "xgboost_model.pkl")
    joblib.dump(threshold, MODEL_DIR / "threshold.pkl")
    joblib.dump(list(X_train.columns), MODEL_DIR / "feature_columns.pkl")

    metrics = {
        "threshold": threshold,
        "average_precision": float(average_precision),
        "roc_auc": float(roc_auc),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "scale_pos_weight": float(scale_pos_weight),
        "best_iteration": best_iteration,
    }

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    # Save the predictions for the test set to a CSV file
    predictions_df = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "fraud_probability": test_probabilities,
        "predicted": test_predictions,
    })
    predictions_df.to_csv(
        RESULTS_DIR / "test_predictions.csv", index=False
    )

    # Save feature importance for the XGBoost model (the contribution of each feature to the model's predictions)
    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        RESULTS_DIR / "feature_importance.csv", index=False
    )

    # Print summary of results
    print("\n=== Test Results ===")
    print(f"Decision threshold: {threshold:.4f}")
    print(f"Average precision (PR-AUC): {average_precision:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, test_predictions,
        target_names=["Legitimate", "Fraud"],
        zero_division=0,
    ))
    print("Confusion matrix:")
    print(matrix)
    print(f"\nModel saved to: {MODEL_DIR}")
    print(f"Metrics saved to: {RESULTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
