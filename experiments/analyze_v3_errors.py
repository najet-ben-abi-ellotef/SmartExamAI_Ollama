
import pandas as pd
from pathlib import Path

# =====================================================
# 1. CHARGER LES RESULTATS V3
# =====================================================

FILE = "results/validation/gemma_validation_v3.csv"

df = pd.read_csv(FILE)

print("=" * 60)
print("ANALYSE DES ERREURS - GEMMA V3")
print("=" * 60)

print("\nDimensions :", df.shape)
print("\nColonnes disponibles :")
print(df.columns.tolist())


# =====================================================
# 2. IDENTIFIER LES COLONNES DE NOTES
# =====================================================

true_candidates = [
    "grades_round",
    "human_grade",
    "true_grade",
    "grade"
]

pred_candidates = [
    "gemma_grade",
    "gemma_v3_grade",
    "predicted_grade",
    "score"
]

true_col = next((c for c in true_candidates if c in df.columns), None)
pred_col = next((c for c in pred_candidates if c in df.columns), None)

if true_col is None or pred_col is None:
    raise ValueError(
        "Colonnes de notes introuvables. "
        "Vérifie les noms affichés ci-dessus."
    )

print("\nNote humaine :", true_col)
print("Note Gemma V3 :", pred_col)


# =====================================================
# 3. IDENTIFIER LES REPONSES MAL NOTEES
# =====================================================

df["error"] = df[pred_col] - df[true_col]

errors = df[df[pred_col] != df[true_col]].copy()

print("\nNombre total de réponses incorrectement notées :", len(errors))
print("Nombre de réponses correctement notées :", len(df) - len(errors))


# =====================================================
# 4. CAS IMPORTANT : NOTE HUMAINE 1, GEMMA 2
# =====================================================

overestimated = df[
    (df[true_col] == 1) &
    (df[pred_col] == 2)
].copy()

print("\n" + "=" * 60)
print("REPONSES PARTIELLES NOTEES 2 PAR GEMMA")
print("=" * 60)

print("Nombre :", len(overestimated))

# Afficher les colonnes disponibles utiles
display_candidates = [
    "question",
    "student_answer",
    "ref_answer",
    true_col,
    pred_col,
    "concepts_present",
    "concepts_missing",
    "incorrect_statements",
    "justification"
]

display_cols = [c for c in display_candidates if c in overestimated.columns]

print(overestimated[display_cols].head(10).to_string(index=False))


# =====================================================
# 5. EXPORTER LES ERREURS
# =====================================================

errors.to_csv("results/comparisons/gemma_v3_all_errors.csv", index=False)

overestimated.to_csv(
    "results/comparisons/gemma_v3_overestimated_answers.csv",
    index=False
)

print("\nFichiers générés :")
print("- gemma_v3_all_errors.csv")
print("- gemma_v3_overestimated_answers.csv")

print("\nAnalyse terminée.")
