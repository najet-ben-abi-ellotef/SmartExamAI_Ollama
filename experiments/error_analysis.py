
import pandas as pd

# Charger les résultats de Gemma
df = pd.read_csv("results/validation/gemma_validation_results.csv")

# Convertir les notes en entiers
df["grades_round"] = df["grades_round"].astype(int)
df["gemma_grade"] = df["gemma_grade"].astype(int)

# Définir les différents types d'erreurs
df["error_type"] = "Correct"

df.loc[
    (df["grades_round"] == 2) & (df["gemma_grade"] == 1),
    "error_type"
] = "Humain 2 -> Gemma 1"

df.loc[
    (df["grades_round"] == 0) & (df["gemma_grade"] == 1),
    "error_type"
] = "Humain 0 -> Gemma 1"

df.loc[
    (df["grades_round"] == 1) & (df["gemma_grade"] == 2),
    "error_type"
] = "Humain 1 -> Gemma 2"

# Afficher le nombre de cas par catégorie
print("\n===== DISTRIBUTION DES ERREURS =====")
print(df["error_type"].value_counts())

# Extraire les erreurs
errors = df[df["error_type"] != "Correct"].copy()

# Afficher les questions, réponses et justifications
for error_type in [
    "Humain 2 -> Gemma 1",
    "Humain 0 -> Gemma 1",
    "Humain 1 -> Gemma 2"
]:

    subset = errors[errors["error_type"] == error_type]

    print("\n" + "=" * 70)
    print(error_type)
    print("Nombre de cas :", len(subset))
    print("=" * 70)

    for idx, row in subset.iterrows():

        print(f"\n--- Réponse {idx + 1} ---")
        print("Question ID :", row["question_id"])
        print("Question :", row["question"])
        print("Réponse de référence :", row["ref_answer"])
        print("Réponse étudiant :", row["student_answer"])
        print("Note humaine :", row["grades_round"])
        print("Note Gemma :", row["gemma_grade"])
        print("Justification Gemma :", row["gemma_justification"])
