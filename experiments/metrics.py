
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    confusion_matrix,
    classification_report,
    cohen_kappa_score
)

from scipy.stats import spearmanr

# Charger les résultats
df = pd.read_csv("results/validation/gemma_validation_results.csv")

# Garder uniquement les évaluations terminées
df = df.dropna(subset=["grades_round", "gemma_grade"]).copy()

y_true = df["grades_round"].astype(int)
y_pred = df["gemma_grade"].astype(int)

# Calcul des métriques
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
accuracy = accuracy_score(y_true, y_pred)
spearman, p_value = spearmanr(y_true, y_pred)
kappa = cohen_kappa_score(y_true, y_pred, weights="quadratic")

print("===== GEMMA 3:4B - VALIDATION =====")
print("Nombre de réponses :", len(df))
print("MAE :", round(mae, 4))
print("RMSE :", round(rmse, 4))
print("Accuracy :", round(accuracy, 4))
print("Spearman :", round(spearman, 4))
#print("P-value :", round(p_value, 6))
print(f"P-value : {p_value:.10e}")
print("Kappa quadratique :", round(kappa, 4))

print("\nMatrice de confusion :")
print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2]))

print("\nRapport de classification :")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2],
    zero_division=0
))
