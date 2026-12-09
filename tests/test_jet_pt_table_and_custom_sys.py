"""Per-jet-pT HEPData table selection and custom-data systematics (plot_results_STAT_utils)."""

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

try:
    from jetscape_analysis.data_curation import hepdata_utils

    DATA = Path(hepdata_utils.BASE_DATA_DIR) / "data" / "2760" / "inclusive_chjet" / "mass_alice"
except ImportError:  # pragma: no cover
    DATA = Path("/nonexistent")


def _block(sqrts, observable_type, observable):
    config = yaml.safe_load((REPO / "config" / f"STAT_{sqrts}.yaml").read_text())
    return config[observable_type][observable]


def test_same_range():
    assert plot_utils._same_range("60.0_80.0", "60_80")
    assert plot_utils._same_range(" 100_120", "100.0_120.0")
    assert not plot_utils._same_range("60.0_80.0", "80.0_100.0")
    assert not plot_utils._same_range("a_b", "60_80")


@pytest.mark.skipif(not DATA.exists(), reason="HEPData submodule not checked out")
@pytest.mark.parametrize(("pt_index", "table"), [(0, "Table 4"), (1, "Table 5"), (2, "Table 6")])
def test_mass_alice_selects_the_table_of_its_jet_pt_bin(pt_index, table):
    """mass_alice keys its PbPb tables by `pt`; every jet-pT bin used to get Table 4 (60-80 GeV)."""
    block = _block(2760, "inclusive_chjet", "mass_alice")
    utils = plot_utils.PlotUtils()
    hd, entry = utils._resolve_data_hepdata_table(
        block, True, 2760, "inclusive_chjet", "mass_alice", [0, 10], "_R0.4", f"_pt{pt_index}"
    )
    assert entry["table"] == table
    assert hd is not None


@pytest.mark.skipif(not DATA.exists(), reason="HEPData submodule not checked out")
def test_single_pt_value_does_not_constrain():
    """A `pt` that is the same for every table (a spectrum's overall range) must not drop matches."""
    block = _block(2760, "inclusive_chjet", "pt_alice")
    utils = plot_utils.PlotUtils()
    _hd, entry = utils._resolve_data_hepdata_table(
        block, True, 2760, "inclusive_chjet", "pt_alice", [0, 10], "_R0.2", "_pt0"
    )
    assert entry is not None


@pytest.mark.parametrize("observable", ["Dpt_cms", "Dz_cms"])
@pytest.mark.parametrize(("centrality_index", "pt_index"), [(0, 0), (1, 1), (2, 2)])
def test_custom_data_systematics_added_in_quadrature(monkeypatch, observable, centrality_index, pt_index):
    block = _block(2760, "inclusive_jet", observable)
    monkeypatch.chdir(REPO)
    raw = yaml.safe_load((REPO / f"data/STAT/2760/inclusive_jet/{observable}/custom_data.yaml").read_text())
    with mock.patch.object(plot_utils, "ROOT") as root:
        plot_utils.PlotUtils().tgraph_from_yaml(
            block, True, 2760, "inclusive_jet", observable, centrality_index, f"_R0.3_pt{pt_index}"
        )
    _n, _x, y, _exl, _exh, eyl, eyh = root.TGraphAsymmErrors.call_args.args
    aa = raw[f"data_AA_R0.3_pt{pt_index}"]
    c = centrality_index
    np.testing.assert_allclose(y, aa["y"][c])
    np.testing.assert_allclose(eyh, np.hypot(aa["y_err"][c], aa["y_sys_high"][c]))
    np.testing.assert_allclose(eyl, np.hypot(aa["y_err"][c], aa["y_sys_low"][c]))
    assert np.all(eyh > np.asarray(aa["y_err"][c]))


def test_dpt_cms_highest_bin_against_the_cms_table(monkeypatch):
    """hin_12_013_data_6.txt, 0-10 %, 40.9-59.3 GeV: -0.00006 +- 0.00014 (DSYS=+0.00263,-0.00278)."""
    monkeypatch.chdir(REPO)
    with mock.patch.object(plot_utils, "ROOT") as root:
        plot_utils.PlotUtils().tgraph_from_yaml(
            _block(2760, "inclusive_jet", "Dpt_cms"), True, 2760, "inclusive_jet", "Dpt_cms", 0, "_R0.3_pt0"
        )
    *_rest, eyl, eyh = root.TGraphAsymmErrors.call_args.args
    assert eyh[-1] == pytest.approx(np.hypot(0.00014, 0.00263))
    assert eyl[-1] == pytest.approx(np.hypot(0.00014, 0.00278))


def test_custom_data_without_systematics_is_unchanged(monkeypatch):
    block = _block(2760, "inclusive_jet", "Dpt_cms")
    monkeypatch.chdir(REPO)
    raw = yaml.safe_load((REPO / "data/STAT/2760/inclusive_jet/Dpt_cms/custom_data.yaml").read_text())
    with mock.patch.object(plot_utils, "ROOT") as root:
        plot_utils.PlotUtils().tgraph_from_yaml(block, False, 2760, "inclusive_jet", "Dpt_cms", 1, "_R0.3_pt2")
    *_rest, eyl, eyh = root.TGraphAsymmErrors.call_args.args
    np.testing.assert_allclose(eyl, raw["data_pp_R0.3_pt2"]["y_err"][1])
    np.testing.assert_allclose(eyh, raw["data_pp_R0.3_pt2"]["y_err"][1])
