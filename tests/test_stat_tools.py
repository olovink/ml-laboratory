from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as scipy_stats

from ml_lab.stat_tools import (
    confidence_interval,
    friedman_test,
    holm_bonferroni,
    nemenyi_critical_difference,
    pairwise_wilcoxon,
    rank_groups,
)


def test_confidence_interval_matches_manual_t_interval() -> None:
    values = np.array([0.80, 0.82, 0.79, 0.85, 0.81])
    result = confidence_interval(values, confidence=0.95)
    assert result["mean"] == pytest.approx(float(values.mean()))
    sem = values.std(ddof=1) / np.sqrt(len(values))
    critical = scipy_stats.t.ppf(0.975, df=len(values) - 1)
    assert result["half_width"] == pytest.approx(critical * sem)
    assert result["low"] == pytest.approx(result["mean"] - result["half_width"])
    assert result["high"] == pytest.approx(result["mean"] + result["half_width"])


def test_confidence_interval_handles_single_value() -> None:
    result = confidence_interval([0.5])
    assert result["mean"] == 0.5
    assert np.isnan(result["half_width"])


def test_friedman_matches_scipy() -> None:
    scores = np.array(
        [
            [0.90, 0.80, 0.75],
            [0.85, 0.82, 0.70],
            [0.88, 0.79, 0.72],
            [0.91, 0.81, 0.74],
        ]
    )
    ours = friedman_test(scores)
    theirs = scipy_stats.friedmanchisquare(*(scores[:, i] for i in range(3)))
    assert ours["statistic"] == pytest.approx(float(theirs.statistic))
    assert ours["p_value"] == pytest.approx(float(theirs.pvalue))
    assert np.sum(ours["mean_ranks"]) == pytest.approx(3 * 2.0)


def test_friedman_ranks_higher_score_as_better() -> None:
    scores = np.array([[0.90, 0.80, 0.70], [0.85, 0.80, 0.75]])
    result = friedman_test(scores)
    np.testing.assert_allclose(result["mean_ranks"], [1.0, 2.0, 3.0])


def test_holm_bonferroni_known_values() -> None:
    # Sorted raw p-values 0.01, 0.02, 0.04 with m=3:
    # 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04.
    adjusted = holm_bonferroni([0.04, 0.01, 0.02])
    np.testing.assert_allclose(adjusted, [0.04, 0.03, 0.04])


def test_pairwise_wilcoxon_is_symmetric_and_corrected() -> None:
    scores = np.array(
        [
            [0.90, 0.80, 0.75],
            [0.85, 0.82, 0.70],
            [0.88, 0.79, 0.72],
            [0.91, 0.81, 0.74],
        ]
    )
    result = pairwise_wilcoxon(scores)
    adjusted = result["adjusted_p_values"]
    assert adjusted.shape == (3, 3)
    assert np.isnan(np.diag(adjusted)).all()
    assert adjusted[0, 1] == adjusted[1, 0]
    assert len(result["pairs"]) == 3
    for pair in result["pairs"]:
        assert pair["adjusted_p"] >= pair["raw_p"] - 1e-12
        assert 0.0 <= pair["raw_p"] <= 1.0


def test_friedman_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        friedman_test(np.array([1.0, 2.0, 3.0]))


def test_nemenyi_critical_difference_formula() -> None:
    result = nemenyi_critical_difference([1.0, 2.0, 3.0], n_datasets=10)
    assert result["q_alpha"] == pytest.approx(2.343, abs=0.01)
    expected = result["q_alpha"] * np.sqrt(3 * 4 / (6 * 10))
    assert result["critical_difference"] == pytest.approx(expected)


def test_rank_groups_connect_close_models() -> None:
    groups = rank_groups([1.0, 1.5, 3.0], critical_difference=1.0)
    assert groups == [[0, 1]]
