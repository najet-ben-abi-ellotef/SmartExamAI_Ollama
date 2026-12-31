
from src.grading_engine import GradingEngine

engine = GradingEngine()

result = engine.grade(
    question="What is the main idea of an SVM?",
    reference=(
        "An SVM finds a hyperplane that maximizes "
        "the margin between classes."
    ),
    student_answer=(
        "An SVM separates data using a hyperplane "
        "and maximizes the margin."
    )
)

print("\nSMART EXAM AI - TEST")
print("--------------------")
print("Score:", result["score"])
print("Justification:", result["justification"])
