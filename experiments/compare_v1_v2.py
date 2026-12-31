
import pandas as pd
import numpy as np

from scipy.stats import spearmanr

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIGURATION
# ============================================================

V1_FILE = "results/validation/gemma_validation_results.csv"
V2_FILE = "results/validation/gemma_validation_v2.csv"

HUMAN_COL = "grades_round"
PRED_COL = "gemma_grade"

LABELS = [0, 1, 2]


# ============================================================
# LOAD RESULTS
# ============================================================

v1 = pd.read_csv(V1_FILE)
v2 = pd.read_csv(V2_FILE)

for name, df in [("V1", v1), ("V2", v2)]:

    required = [HUMAN_COL, PRED_COL]

    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' missing from {name} file."
            )

    df[HUMAN_COL] = pd.to_numeric(
        df[HUMAN_COL], errors="raise"
    )

    df[PRED_COL] = pd.to_numeric(
        df[PRED_COL], errors="coerce"
    )

    if df[PRED_COL].isna().any():
        raise ValueError(
            f"{name} contains missing predictions."
        )

    if len(df) != 114:
        raise ValueError(
            f"{name} contains {len(df)} rows instead of 114."
        )

# Verify that both files use the same human grades and order
if not np.array_equal(
    v1[HUMAN_COL].to_numpy(),
    v2[HUMAN_COL].to_numpy()
):
    raise ValueError(
        "Human grades or row order differ between V1 and V2."
    )


# ============================================================
# METRICS FUNCTION
# ============================================================

def calculate_metrics(df, version):

    y_true = df[HUMAN_COL].astype(int)
    y_pred = df[PRED_COL].astype(int)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    accuracy = accuracy_score(y_true, y_pred)

    spearman, p_value = spearmanr(
        y_true,
        y_pred
    )

    qwk = cohen_kappa_score(
        y_true,
        y_pred,
        weights="quadratic"
    )

    print("\n" + "=" * 60)
    print(f"RESULTS {version}")
    print("=" * 60)

    print(f"MAE                  : {mae:.4f}")
    print(f"RMSE                 : {rmse:.4f}")
    print(f"Accuracy             : {accuracy:.4f}")
    print(f"Spearman             : {spearman:.4f}")
    print(f"P-value              : {p_value:.10e}")
    print(f"Quadratic Weighted Kappa: {qwk:.4f}")

    print("\nConfusion Matrix:")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    return {
        "Version": version,
        "MAE": mae,
        "RMSE": rmse,
        "Accuracy": accuracy,
        "Spearman": spearman,
        "P-value": p_value,
        "QWK": qwk
    }


# ============================================================
# EVALUATE V1 AND V2
# ============================================================

metrics_v1 = calculate_metrics(v1, "GEMMA V1")
metrics_v2 = calculate_metrics(v2, "GEMMA V2")


# ============================================================
# COMPARISON
# ============================================================

comparison = pd.DataFrame([
    metrics_v1,
    metrics_v2
])

print("\n" + "=" * 60)
print("V1 vs V2 COMPARISON")
print("=" * 60)

print(
    comparison[
        [
            "Version",
            "MAE",
            "RMSE",
            "Accuracy",
            "Spearman",
            "QWK"
        ]
    ].to_string(index=False)
)

comparison.to_csv(
    "results/comparisons/comparison_v1_v2.csv",
    index=False
)

print("\nComparison saved in comparison_v1_v2.csv")


# ============================================================
# AUTOMATIC INTERPRETATION
# ============================================================

print("\n" + "=" * 60)
print("INTERPRETATION")
print("=" * 60)

if metrics_v2["MAE"] < metrics_v1["MAE"]:
    print("V2 improves MAE.")
else:
    print("V2 does not improve MAE.")

if metrics_v2["RMSE"] < metrics_v1["RMSE"]:
    print("V2 improves RMSE.")
else:
    print("V2 does not improve RMSE.")

if metrics_v2["Accuracy"] > metrics_v1["Accuracy"]:
    print("V2 improves Accuracy.")
else:
    print("V2 does not improve Accuracy.")

if metrics_v2["QWK"] > metrics_v1["QWK"]:
    print("V2 improves Quadratic Weighted Kappa.")
else:
    print("V2 does not improve Quadratic Weighted Kappa.")

if metrics_v2["Spearman"] > metrics_v1["Spearman"]:
    print("V2 improves Spearman correlation.")
else:
    print("V2 does not improve Spearman correlation.")
