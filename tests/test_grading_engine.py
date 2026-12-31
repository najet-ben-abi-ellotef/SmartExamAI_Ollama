import pytest
from unittest.mock import Mock
from src.grading_engine import GradingEngine


@pytest.fixture
def engine():
    obj = GradingEngine()
    obj.client = Mock()
    return obj


def test_classic_mode_keeps_scale_of_two(engine):
    engine.client.chat.return_value = {"score": 2, "justification": "Correct."}
    result = engine.grade("Q?", "Reference", "Student answer", mode="classic")
    assert result["score"] == 2
    assert result["max_score"] == 2
    assert result["grading_mode"] == "classic"


def test_exam_mode_sums_rubric_criteria(engine):
    engine.client.chat.return_value = {
        "criteria_scores": {
            "essential_concepts": 6,
            "scientific_accuracy": 4,
            "completeness": 3,
            "relevance_coherence": 2,
        },
        "justification": "Good answer, some details missing.",
    }
    result = engine.grade("Q?", "Reference", "Student answer", mode="exam")
    assert result["score"] == 15
    assert result["max_score"] == 20
    assert result["grading_mode"] == "exam"


def test_empty_answer_returns_zero_without_calling_model(engine):
    result = engine.grade("Q?", "Reference", "", mode="exam")
    assert result["score"] == 0
    assert result["max_score"] == 20
    engine.client.chat.assert_not_called()


def test_rejects_out_of_range_exam_criterion(engine):
    engine.client.chat.return_value = {
        "criteria_scores": {
            "essential_concepts": 9,
            "scientific_accuracy": 4,
            "completeness": 3,
            "relevance_coherence": 2,
        },
        "justification": "Invalid.",
    }
    with pytest.raises(ValueError):
        engine.grade("Q?", "Reference", "Answer", mode="exam")


def test_rejects_unknown_mode(engine):
    with pytest.raises(ValueError):
        engine.grade("Q?", "Reference", "Answer", mode="other")
