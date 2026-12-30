import pytest

from risk_engine.risk import score_paths


def test_score_paths_rejects_mismatched_path_and_probability_counts():
    paths = [[[0.0, 0.0], [1.0, 0.0]]]

    with pytest.raises(ValueError, match="exactly one probability"):
        score_paths(paths, [])


def test_score_paths_returns_one_result_per_path():
    paths = [
        [[0.0, 1.0], [1.0, 1.0]],
        [[0.0, 3.0], [1.0, 3.0]],
    ]

    results = score_paths(paths, [0.7, 0.3])

    assert len(results) == len(paths)
    assert all("risk_level" in result for result in results)
