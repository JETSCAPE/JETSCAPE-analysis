"""HEPData tables with value-less rows on a coarser binning (plot_results_STAT_utils)."""

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import yaml

sys.modules.setdefault("ROOT", mock.MagicMock())
REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "plot"))
plot_utils = pytest.importorskip("plot_results_STAT_utils")


def _rows(bins, values):
    return [{"low": lo, "high": hi} for lo, hi in bins], [{"value": v} for v in values]


def test_blank_coarse_rows_are_dropped():
    # ALICE pi R_AA layout: a blank 6-7 row sits between the measured 6-6.5 and 6.5-7 bins
    ind, dep = _rows([(5.5, 6.0), (6.0, 6.5), (6.0, 7.0), (6.5, 7.0), (7.0, 8.0)], [0.12, 0.125, "-", 0.129, 0.13])
    assert plot_utils.PlotUtils._axis_from_independent_values(ind) is None
    kept_ind, kept_dep = plot_utils._drop_blank_rows(ind, dep)
    edges = plot_utils.PlotUtils._axis_from_independent_values(kept_ind)[0]
    np.testing.assert_array_equal(edges, [5.5, 6.0, 6.5, 7.0, 8.0])
    assert [d["value"] for d in kept_dep] == [0.12, 0.125, 0.129, 0.13]


def test_nothing_to_drop_or_mismatched_rows():
    ind, dep = _rows([(1, 2), (2, 3)], [1.0, 2.0])
    assert plot_utils._drop_blank_rows(ind, dep) is None
    assert plot_utils._drop_blank_rows(ind, dep[:1]) is None
    assert plot_utils._drop_blank_rows(ind, [{"value": "-"}, {"value": ""}]) is None


def _pi_block(observable):
    config = yaml.safe_load((REPO / "config" / "STAT_2760.yaml").read_text())
    return config["hadron"][observable]


try:
    from jetscape_analysis.data_curation import hepdata_utils

    DATA = Path(hepdata_utils.BASE_DATA_DIR) / "data" / "2760" / "hadron"
except ImportError:  # pragma: no cover
    DATA = Path("/nonexistent")


@pytest.mark.skipif(not (DATA / "pt_pi_alice").exists(), reason="HEPData submodule not checked out")
@pytest.mark.parametrize(
    ("observable", "centrality", "n_bins"),
    [("pt_pi_alice", [0, 5], 63), ("pt_pi_alice", [20, 40], 63), ("pt_pi0_alice", [0, 10], 19)],
)
def test_pion_raa_binning_matches_spectra(observable, centrality, n_bins):
    # With skip_AA_ratio False the PbPb arm books on the R_AA table; it must give the spectra binning, so the
    # per-task histograms are booked as before and divide cleanly by the pp reference.
    block = _pi_block(observable)
    assert not block.get("skip_AA_ratio", False)
    utils = plot_utils.PlotUtils()
    aa = utils.bins_from_data_block(block, True, 2760, "hadron", observable, centrality)
    assert len(aa) == n_bins + 1
    assert np.all(np.diff(aa) > 0)
    assert aa[0] == pytest.approx(1.0 if observable == "pt_pi0_alice" else 0.1)
    assert aa[-1] == pytest.approx(20.0)
