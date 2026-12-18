"""pp runs book R_AA observables without a measured pp spectrum on the R_AA binning (histogram_results_STAT)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml

REPO = Path(__file__).parent.parent
try:
    from jetscape_analysis.data_curation import hepdata_utils

    CURATION = Path(hepdata_utils.BASE_DATA_DIR) / "data"
except ImportError:  # pragma: no cover
    CURATION = Path("/nonexistent")
needs_hepdata = pytest.mark.skipif(
    not (CURATION / "200" / "hadron" / "pt_pi0_phenix").exists(), reason="HEPData submodule not checked out"
)


@pytest.fixture(scope="module")
def modules():
    with mock.patch.dict(sys.modules, {"ROOT": mock.MagicMock()}):
        sys.path.insert(0, str(REPO / "plot"))
        import plot_results_STAT_utils  # noqa: PLC0415
        from plot import histogram_results_STAT  # noqa: PLC0415

        yield histogram_results_STAT, plot_results_STAT_utils


def _book(modules, monkeypatch, sqrts, observable, is_AA, **override):
    histogram_module, utils_module = modules
    monkeypatch.chdir(REPO)
    block = yaml.safe_load((REPO / f"config/STAT_{sqrts}.yaml").read_text())["hadron"][observable] | override
    booked = []
    stub = SimpleNamespace(
        config={"hadron": {observable: block}},
        is_AA=is_AA,
        sqrts=sqrts,
        observable_centrality_list=[],
        plot_utils=utils_module.PlotUtils(),
        histogram_observable=lambda **kw: booked.append(kw),
        maybe_book_raa_denom=lambda **_kw: None,
    )
    histogram_module.HistogramResults.histogram_hadron_observables(stub, observable_type="hadron")
    return block, booked, stub.plot_utils


@needs_hepdata
@pytest.mark.parametrize(
    ("sqrts", "observable"), [(200, "pt_pi0_phenix"), (2760, "pt_pi_alice"), (2760, "pt_pi0_alice")]
)
def test_pp_books_on_the_raa_binning(modules, monkeypatch, sqrts, observable):
    block, booked, utils = _book(modules, monkeypatch, sqrts, observable, is_AA=False)
    assert [b["centrality"] for b in booked] == block["centrality"]
    for b in booked:
        c = b["centrality"]
        assert not utils.bins_from_config(block, sqrts, "hadron", observable, c, 0, is_AA=False).any()
        np.testing.assert_array_equal(
            b["bins"], utils.bins_from_config(block, sqrts, "hadron", observable, c, 0, is_AA=True)
        )


@needs_hepdata
def test_phenix_pi0_is_raa_with_15_bins(modules, monkeypatch):
    block, booked, _utils = _book(modules, monkeypatch, 200, "pt_pi0_phenix", is_AA=True)
    assert block["skip_AA_ratio"] is False
    edges = booked[0]["bins"]
    assert len(edges) == 16
    assert (edges[0], edges[-1]) == (5.0, 20.0)


def test_pp_not_booked_when_compared_as_a_spectrum(modules, monkeypatch):
    _block, booked, _utils = _book(modules, monkeypatch, 200, "pt_pi0_phenix", is_AA=False, skip_AA_ratio=True)
    assert booked == []


def _book_chjet(modules, monkeypatch, sqrts, observable, is_AA, **override):
    histogram_module, utils_module = modules
    monkeypatch.chdir(REPO)
    observable_type = "hadron_trigger_chjet"
    block = yaml.safe_load((REPO / f"config/STAT_{sqrts}.yaml").read_text())[observable_type][observable] | override
    booked = []
    stub = SimpleNamespace(
        config={observable_type: {observable: block}},
        is_AA=is_AA,
        sqrts=sqrts,
        observable_centrality_list=[],
        plot_utils=utils_module.PlotUtils(),
        histogram_observable=lambda **kw: booked.append(kw),
    )
    stub._pp_bins_on_ratio_if_unmeasured = MethodType(
        histogram_module.HistogramResults._pp_bins_on_ratio_if_unmeasured, stub
    )
    histogram_module.HistogramResults.histogram_hadron_trigger_chjet_observables(stub, observable_type=observable_type)
    return block, booked, stub.plot_utils


@needs_hepdata
def test_pp_books_alice_iaa_on_the_ratio_binning(modules, monkeypatch):
    """2.76 TeV ALICE I_AA is compared as AA/pp but has no pp table: pp books it on the I_AA binning, every R."""
    block, booked, utils = _book_chjet(modules, monkeypatch, 2760, "IAA_pt_alice", is_AA=False)
    assert block["skip_AA_ratio"] is False
    by_name = {b["column_name"]: b["bins"] for b in booked}
    # Low and high trigger per R, plus the trigger count that normalizes them
    assert len(by_name) == 2 * len(block["jet"]["R"]) + 1
    assert "hadron_trigger_chjet_IAA_pt_alice_trigger_pt" in by_name
    c = block["centrality"][0]
    args = (block, 2760, "hadron_trigger_chjet", "IAA_pt_alice", c, 0)
    for jet_R in block["jet"]["R"]:
        assert not utils.bins_from_config(*args, f"_R{jet_R}", is_AA=False).any()
        expected = utils.bins_from_config(*args, f"_R{jet_R}", is_AA=True)
        assert expected.any()
        for trigger in ("lowTrigger", "highTrigger"):
            np.testing.assert_array_equal(by_name[f"hadron_trigger_chjet_IAA_pt_alice_R{jet_R}_{trigger}"], expected)


@needs_hepdata
def test_pp_skips_alice_iaa_when_compared_as_a_distribution(modules, monkeypatch):
    _block, booked, _utils = _book_chjet(modules, monkeypatch, 2760, "IAA_pt_alice", is_AA=False, skip_AA_ratio=True)
    assert booked == []
