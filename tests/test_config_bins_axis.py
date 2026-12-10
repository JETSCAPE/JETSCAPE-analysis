"""Center-only HEPData points placed in configured bins (plot_results_STAT_utils)."""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.modules.setdefault("ROOT", mock.MagicMock())
sys.path.insert(0, str(Path(__file__).parent.parent / "plot"))
plot_utils = pytest.importorskip("plot_results_STAT_utils")


def test_points_go_to_the_bin_that_contains_them():
    # CMS-like table: mean pT per bin, one bin (12-16) missing, points below the configured range
    values = [{"value": v} for v in (4.38, 5.41, 6.75, 8.83, 10.9, 18.3)]
    edges, centers, exl, exh = plot_utils.PlotUtils._axis_from_config_bins(values, [5, 6, 8, 10, 12, 16, 22])
    np.testing.assert_array_equal(edges, [5, 6, 8, 10, 12, 16, 22])
    assert np.isnan(centers[0])  # 4.38 is below the configured range
    np.testing.assert_allclose(centers[1:], [5.5, 7, 9, 11, 19])  # 18.3 -> 16-22, not the next index
    np.testing.assert_allclose(exl[1:], [0.5, 1, 1, 1, 3])
    np.testing.assert_allclose(exh[1:], [0.5, 1, 1, 1, 3])


def test_two_points_in_one_bin_is_refused():
    values = [{"value": v} for v in (5.2, 5.8)]
    assert plot_utils.PlotUtils._axis_from_config_bins(values, [5, 6, 8]) is None


def test_center_only():
    assert plot_utils._center_only([{"value": 1.0}, {"value": 2.0}])
    assert not plot_utils._center_only([{"low": 1.0, "high": 2.0}])
    assert not plot_utils._center_only([])
