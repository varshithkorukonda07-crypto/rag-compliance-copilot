from src.guardrails import hallucination_score, grounded


def test_hallucination_zero_when_answer_subset_of_context():
    assert hallucination_score("soc 2 access", ["soc 2 access reviews quarterly"]) == 0.0


def test_grounded_passes_when_overlap_above_threshold():
    assert grounded("soc 2 access reviews", ["soc 2 access reviews quarterly"], 0.3)
