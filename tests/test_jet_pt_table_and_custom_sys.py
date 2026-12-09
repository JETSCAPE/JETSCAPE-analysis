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
    hepdata_utils = None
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


@pytest.mark.parametrize(("is_AA", "centrality_index", "pt_index"), [(False, 0, 1), (True, 3, 0), (True, 0, 3)])
def test_xj_atlas_statistical_and_systematic_errors(monkeypatch, is_AA, centrality_index, pt_index):
    """xj_atlas carries the ATLAS statistical errors (y_err) and systematics (y_sys_*), added in quadrature."""
    block = _block(2760, "dijet_trigger_jet", "xj_atlas")
    monkeypatch.chdir(REPO)
    raw = yaml.safe_load((REPO / "data/STAT/2760/dijet_trigger_jet/xj_atlas/custom_data.yaml").read_text())
    with mock.patch.object(plot_utils, "ROOT") as root:
        plot_utils.PlotUtils().tgraph_from_yaml(
            block, is_AA, 2760, "dijet_trigger_jet", "xj_atlas", centrality_index, f"_R0.4_pt{pt_index}"
        )
    _n, _x, y, _exl, _exh, eyl, eyh = root.TGraphAsymmErrors.call_args.args
    entry = raw[f"data_{'AA' if is_AA else 'pp'}_R0.4_pt{pt_index}"]
    pick = (lambda v: v[centrality_index]) if is_AA else (lambda v: v)
    np.testing.assert_allclose(y, pick(entry["y"]))
    np.testing.assert_allclose(eyh, np.hypot(pick(entry["y_err"]), pick(entry["y_sys_high"])))
    np.testing.assert_allclose(eyl, eyh)


def test_xj_atlas_pp_first_bin_against_the_atlas_histograms(monkeypatch):
    """pp.R04.Aug19.root, h0_pt1, lowest non-zero xJ bin: TH1 error 0.008884 (stat), graph 0.012916 (sys)."""
    monkeypatch.chdir(REPO)
    with mock.patch.object(plot_utils, "ROOT") as root:
        plot_utils.PlotUtils().tgraph_from_yaml(
            _block(2760, "dijet_trigger_jet", "xj_atlas"), False, 2760, "dijet_trigger_jet", "xj_atlas", 0, "_R0.4_pt1"
        )
    *_rest, _eyl, eyh = root.TGraphAsymmErrors.call_args.args
    assert eyh[0] == pytest.approx(np.hypot(0.008883896361949218, 0.012915994224009826))


def test_nsubjettiness_alice_uses_the_kt_table():
    """The analysis computes tau2/tau1 with KT_Axes, so the config must point at ALICE's kT-reclustering table."""
    analysis = (REPO / "jetscape_analysis/analysis/analyze_events_STAT.py").read_text()
    assert "axis_definition = fjcontrib.KT_Axes()" in analysis
    block = _block(2760, "hadron_trigger_chjet", "nsubjettiness_alice")
    table = block["data"]["AA"]["hepdata"]["ratio"]["tables"][0]["table"]
    assert table == r"$\frac{\tau_{2}}{\tau_{1}}$ with $k_{T}$ reclustering in Pb-Pb"
    if hepdata_utils is None:  # pragma: no cover
        pytest.skip("hepdata_utils not importable")
    base = Path(hepdata_utils.BASE_DATA_DIR)
    database = yaml.safe_load((base / "hepdata_database.yaml").read_text())
    entry = next(e for e in database["2760/hadron_trigger_chjet/nsubjettiness_alice"] if e["inspire_hep_id"] == 1862792)
    data = yaml.safe_load((base / "data" / entry["directory"] / entry["tables_to_filenames"][table]).read_text())
    assert [v["value"] for v in data["dependent_variables"][0]["values"]] == [0.28, 1.36, 2.45, 0.91]


@pytest.mark.parametrize("table", ["Pt60_80", "Pt80_100", "Pt100_120"])
def test_mass_alice_bins_cover_every_pbpb_point(table):
    """The configured bins must reach every ALICE Pb-Pb jet-mass point (the 80-120 GeV tables run to 26 GeV)."""
    files = list(DATA.glob(f"HEPData-ins1512107-v1-yaml/JetMassALICE_MassPbPb_{table}.yaml"))
    if not files:  # pragma: no cover
        pytest.skip("curation data not available")
    data = yaml.safe_load(files[0].read_text())
    x = np.array([v["value"] for v in data["independent_variables"][0]["values"]], dtype=float)
    bins = np.array(_block(2760, "inclusive_chjet", "mass_alice")["bins"], dtype=float)
    assert np.all((x > bins[0]) & (x < bins[-1]))
    # one point per bin, at its centre
    np.testing.assert_allclose(x, 0.5 * (bins[:-1] + bins[1:])[: len(x)])


def test_no_double_one_over_pt():
    """Spectra the plotter already divides by 2 pi pT per bin must not also carry `scale_by: 1/pt` (double 1/pT)."""
    plotter = (REPO / "plot/plot_results_STAT.py").read_text()
    for sqrts, observable_type, observable in [(200, "hadron", "pt_ch_star"), (200, "hadron", "pt_pi0_phenix")]:
        assert f'observable == "{observable}"' in plotter
        assert "scale_by" not in _block(sqrts, observable_type, observable), observable
