from pathlib import Path

ROOT = Path(__file__).resolve().parent

replacements = {
    "evaluate_test.py": {
        '"test_smart_exam.csv"': '"data/test/test_smart_exam.csv"',
        '"gemma_test_v1_results.csv"': '"results/test/gemma_test_v1_results.csv"',
        '"gemma_test_v1_metrics.csv"': '"results/test/gemma_test_v1_metrics.csv"',
    },
    "generate_gemma_train.py": {
        '"train_e4.csv"': '"data/train/train_e4.csv"',
        '"gemma_train_v1.csv"': '"data/train/gemma_train_v1.csv"',
    },
    "experiments/evaluate.py": {
        '"validation_smart_exam.csv"': '"data/validation/validation_smart_exam.csv"',
        '"gemma_validation_results.csv"': '"results/validation/gemma_validation_results.csv"',
    },
    "experiments/evaluate_v2.py": {
        '"validation_smart_exam.csv"': '"data/validation/validation_smart_exam.csv"',
        '"gemma_validation_v2.csv"': '"results/validation/gemma_validation_v2.csv"',
    },
    "experiments/evaluate_v3.py": {
        '"validation_smart_exam.csv"': '"data/validation/validation_smart_exam.csv"',
        '"gemma_validation_v3.csv"': '"results/validation/gemma_validation_v3.csv"',
        '"gemma_validation_v3_metrics.csv"': '"results/validation/gemma_validation_v3_metrics.csv"',
    },
    "experiments/evaluate_v4.py": {
        '"validation_smart_exam.csv"': '"data/validation/validation_smart_exam.csv"',
        '"gemma_validation_v4.csv"': '"results/validation/gemma_validation_v4.csv"',
        '"gemma_validation_v4_metrics.csv"': '"results/validation/gemma_validation_v4_metrics.csv"',
    },
    "experiments/analyze_v3_errors.py": {
        '"gemma_validation_v3.csv"': '"results/validation/gemma_validation_v3.csv"',
        '"gemma_v3_all_errors.csv"': '"results/comparisons/gemma_v3_all_errors.csv"',
        '"gemma_v3_overestimated_answers.csv"': '"results/comparisons/gemma_v3_overestimated_answers.csv"',
    },
    "experiments/compare_v1_v2.py": {
        '"gemma_validation_results.csv"': '"results/validation/gemma_validation_results.csv"',
        '"gemma_validation_v2.csv"': '"results/validation/gemma_validation_v2.csv"',
        '"comparison_v1_v2.csv"': '"results/comparisons/comparison_v1_v2.csv"',
    },
    "experiments/error_analysis.py": {
        '"gemma_validation_results.csv"': '"results/validation/gemma_validation_results.csv"',
    },
    "experiments/metrics.py": {
        '"gemma_validation_results.csv"': '"results/validation/gemma_validation_results.csv"',
    },
}

for relative_path, changes in replacements.items():
    path = ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Script introuvable : {path}")

    content = path.read_text(encoding="utf-8")
    for old, new in changes.items():
        count = content.count(old)
        if count == 0:
            raise ValueError(f"Texte introuvable dans {relative_path}: {old}")
        content = content.replace(old, new)

    path.write_text(content, encoding="utf-8")
    print(f"[OK] {relative_path}")

print("\nCorrection des chemins terminée.")
