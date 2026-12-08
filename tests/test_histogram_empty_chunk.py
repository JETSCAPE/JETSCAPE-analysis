"""Empty observable chunks keep their all-event normalization (plot/histogram_results_STAT.py).

ROOT is replaced by a mock: only the pure helpers are tested.
"""

from __future__ import annotations

import sys
from unittest import mock

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def histogram_module():
    with mock.patch.dict(sys.modules, {"ROOT": mock.MagicMock()}):
        from plot import histogram_results_STAT  # noqa: PLC0415

        yield histogram_results_STAT


def test_selected_events(histogram_module) -> None:
    has_selected_events = histogram_module.has_selected_events
    assert has_selected_events(pd.DataFrame({"event_weight": [np.nan, 0.5], "x": [None, [1.0]]}))
    assert not has_selected_events(pd.DataFrame({"event_weight": [np.nan, np.nan]}))
    # No event passed any selection: only event-level columns are written
    empty = pd.DataFrame({"event_weight_all": [1.0, 2.0], "centrality_min_all": [0.0, 0.0], "pt_hat": [5.0, 7.0]})
    assert not has_selected_events(empty)
    # The analyzer's stub rows also keep the event identity
    stubs = empty.assign(event_ID=[1, 2], vertex_x=[0.0, 0.1], vertex_y=[0.0, -0.1])
    assert not has_selected_events(stubs)
    assert not has_selected_events(pd.DataFrame())
    with pytest.raises(ValueError, match="without event_weight"):
        has_selected_events(pd.DataFrame({"event_weight_all": [1.0], "hadron_pt_ch_alice": [[1.0]]}))
    with pytest.raises(ValueError, match="needs event_weight_all"):
        has_selected_events(pd.DataFrame({"pt_hat": [5.0]}))


def test_configured_centralities(histogram_module) -> None:
    config = {
        "sqrt_s": 5020,
        "hadron": {
            "pt_ch_alice": {"centrality": [[0, 5], [5, 10]]},
            "pt_ch_cms": {"enabled": False, "centrality": [[70, 90]]},
        },
        "inclusive_jet": {"pt_atlas": {"centrality": [[5, 10], [10, 20]]}, "note": "not a block"},
    }
    assert histogram_module.configured_centralities(config) == [[0, 5], [5, 10], [10, 20]]
    with pytest.raises(ValueError, match="Invalid configured centrality"):
        histogram_module.configured_centralities({"hadron": {"x": {"centrality": [[10, 5]]}}})
