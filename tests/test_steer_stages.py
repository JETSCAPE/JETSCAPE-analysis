"""Tests for the explicit final-analysis stages of plot/steer_aggregate_and_plot_observables.py.

The stages launch hadd and the plotting script; here those commands are recorded, not run, and
the files they would write are created by the stand-in.
"""

from __future__ import annotations

import importlib.util
import logging
import pickle
import shlex
import shutil
import sys
import types
from pathlib import Path

import pytest
import yaml

STEER = Path(__file__).resolve().parents[1] / "plot" / "steer_aggregate_and_plot_observables.py"


def _load(monkeypatch):
    # Only the export stage and the QA plots need these; stub them where they are not installed.
    for name in ("h5py", "matplotlib", "matplotlib.pyplot"):
        try:
            importlib.import_module(name)
        except ImportError:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    spec = importlib.util.spec_from_file_location("_steer_under_test", STEER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def steer(monkeypatch):
    return _load(monkeypatch)


RUNS = {
    "Run0001": {
        "calculation_type": "jet_energy_loss",
        "sqrt_s": 5020,
        "centrality": [0, 10],
        "parametrization": {"type": "exponential", "design_point_index": 3},
    },
    "Run0002": {
        "calculation_type": "jet_energy_loss",
        "sqrt_s": 5020,
        "centrality": [10, 20],
        "parametrization": {"type": "exponential", "design_point_index": 3},
    },
    "Run0003": {"calculation_type": "jet_scattering", "sqrt_s": 5020, "centrality": [0, 100]},
}


@pytest.fixture
def workspace(tmp_path):
    """A run list, the run_info files and per-task histograms for three runs at one facility."""
    stat = tmp_path / "stat"
    listing = stat / "docs" / "DataManagement" / "ana" / "osc"
    listing.mkdir(parents=True)
    (listing / "runs.yaml").write_text(yaml.safe_dump({name: {} for name in RUNS}))
    out = tmp_path / "out"
    for name, info in RUNS.items():
        info_file = out / "run_info" / "osc" / name / f"{name}_info.yaml"
        info_file.parent.mkdir(parents=True)
        info_file.write_text(yaml.safe_dump(info))
        histograms = out / "histograms_per_run" / "osc" / name / "histograms"
        histograms.mkdir(parents=True)
        for task in (0, 1):
            (histograms / f"{name}_{task:04d}_histograms_{task:02d}.root").write_text("x")
    return types.SimpleNamespace(stat=stat, out=out)


class Recorder:
    """Stands in for subprocess: records each command and writes the file it names as output."""

    def __init__(self, fail=()):
        self.commands = []
        self.fail = fail

    def run(self, cmd, check=False, **_kwargs):
        args = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        self.commands.append(args)
        if args[0] == "hadd":
            Path(args[args.index("-f") + 1]).write_text("merged")
        elif "-o" in args:
            target = Path(args[args.index("-o") + 1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "final_results.root").write_text("plotted")
        code = 1 if any(word in args for word in self.fail) else 0
        if check and code:
            msg = f"command failed: {args}"
            raise RuntimeError(msg)
        return types.SimpleNamespace(returncode=code)

    def Popen(self, cmd, **_kwargs):
        code = self.run(cmd).returncode
        return types.SimpleNamespace(wait=lambda: code)


def _stages(steer, workspace, *stages, extra=()):
    steer.configure_stages(
        [
            "--stages",
            *stages,
            "--output-dir",
            str(workspace.out),
            "--stat-xsede-dir",
            str(workspace.stat),
            "--analysis-name",
            "ana",
            "--facilities",
            "osc",
            *extra,
        ]
    )


def test_configure_stages_selects_exactly_the_named_stages(steer, workspace):
    _stages(steer, workspace, "merge", "aggregate", extra=["--hadd-cores", "4"])
    assert (steer.merge_histograms, steer.aggregate_histograms) == (True, True)
    assert not any(
        [
            steer.download_runinfo,
            steer.download_histograms,
            steer.plot_and_save_histograms,
            steer.write_tables,
            steer.plot_global_QA,
            steer.analysis_final_state_hadrons,
        ]
    )
    assert steer.n_cores == 4
    assert steer.n_plot_processes == 1
    assert steer.randomize_run_order is False
    assert steer.local_base_output_dir == workspace.out.resolve()
    assert steer.jetscape_analysis_dir == STEER.parents[1]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--stages", "merge", "merge"], "repeated"),
        (["--stages", "merge", "--facilities", "osc", "osc"], "repeated"),
        (["--stages", "merge", "--analysis-name", "a;b"], "Invalid"),
        (["--stages", "merge", "--hadd-cores", "0"], "positive"),
        (["--stages", "merge", "--facilities", "other"], "Missing run list"),
    ],
)
def test_configure_stages_refuses_bad_input(steer, workspace, capsys, args, message):
    base = {
        "--output-dir": str(workspace.out),
        "--stat-xsede-dir": str(workspace.stat),
        "--analysis-name": "ana",
        "--facilities": "osc",
    }
    given = [a for a in args if a.startswith("--")]
    argv = list(args) + [x for key, value in base.items() if key not in given for x in (key, value)]
    with pytest.raises(SystemExit):
        steer.configure_stages(argv)
    assert message in capsys.readouterr().err


def test_configure_stages_respects_the_slurm_allocation(steer, workspace, monkeypatch, capsys):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    with pytest.raises(SystemExit):
        _stages(steer, workspace, "merge", extra=["--hadd-cores", "3"])
    assert "SLURM_CPUS_PER_TASK" in capsys.readouterr().err


def test_stages_run_one_at_a_time_in_pipeline_order(steer, workspace):
    recorder = Recorder()
    steer.subprocess = recorder
    pkl = workspace.out / "histograms_aggregated" / "design_point_info.pkl"

    _stages(steer, workspace, "merge")
    steer.main(strict=True)
    assert [c[0] for c in recorder.commands] == ["hadd"] * 3
    assert all(c[:4] == ["hadd", "-j", "1", "-f"] for c in recorder.commands)
    assert not pkl.exists(), "the merge stage must not write the aggregation's design-point file"

    recorder.commands.clear()
    _stages(steer, workspace, "aggregate")
    steer.main(strict=True)
    with pkl.open("rb") as f:
        design = pickle.load(f)
    assert set(design) == {(5020, "PbPb", "exponential", 3), (5020, "pp", None, None)}
    aa = design[(5020, "PbPb", "exponential", 3)]
    assert len(aa["files"]) == 2
    assert aa["histogram_aggregated"].name == "histograms_design_point_3.root"

    recorder.commands.clear()
    _stages(steer, workspace, "plot")
    steer.main(strict=True)
    plots = recorder.commands
    assert [c[0] for c in plots] == [sys.executable] * 2
    assert plots[0][plots[0].index("-o") + 1].endswith("plot/5020_pp")
    assert "-r" in plots[1]
    assert plots[1][plots[1].index("-o") + 1].endswith("plot/5020_PbPb_exponential/3")
    assert plots[1][plots[1].index("-m") + 1] == "jetscape"


def test_plot_stage_fails_without_a_pp_reference(steer, workspace):
    steer.subprocess = Recorder()
    _stages(steer, workspace, "merge", "aggregate")
    steer.main(strict=True)
    pkl = workspace.out / "histograms_aggregated" / "design_point_info.pkl"
    with pkl.open("wb") as f:
        pickle.dump({(5020, "PbPb", "exponential", 3): {}}, f)  # no pp entry, so no pp reference is plotted
    _stages(steer, workspace, "plot")
    with pytest.raises(FileNotFoundError, match="Missing pp reference for 5020"):
        steer.main(strict=True)


def test_a_failed_aa_plot_is_an_error_in_parallel_too(steer, workspace):
    steer.subprocess = Recorder(fail=("-r",))
    _stages(steer, workspace, "merge", "aggregate")
    steer.main(strict=True)
    _stages(steer, workspace, "plot", extra=["--plot-processes", "2"])
    with pytest.raises(RuntimeError, match="1 of 1 plotting commands failed"):
        steer.main(strict=True)


def test_module_settings_assigned_after_import_are_used(steer, workspace):
    """The way a driver that imports the module sets it up: flags and str paths set as attributes."""
    recorder = Recorder()
    steer.subprocess = recorder
    for name in (
        "download_runinfo",
        "merge_histograms",
        "aggregate_histograms",
        "plot_and_save_histograms",
        "write_tables",
    ):
        setattr(steer, name, False)
    steer.merge_histograms = True
    steer.local_base_output_dir = str(workspace.out)
    steer.stat_xsede_2021_dir = str(workspace.stat)
    steer.jetscape_analysis_dir = str(STEER.parents[1])
    steer.analysis_name, steer.facilities, steer.n_cores = "ana", ["osc"], 1
    steer.main()
    assert len(recorder.commands) == 3
    assert steer.reananalysis_output_location_base == workspace.out / "histograms_per_run"
    assert steer.base_bookkeeping_path == workspace.stat / "docs" / "DataManagement"
    assert not (workspace.out / "histograms_aggregated" / "design_point_info.pkl").exists()


@pytest.mark.parametrize("n_processes", [1, 2])
def test_run_plot_commands_runs_everything_and_reports_every_failure(steer, tmp_path, n_processes):
    steer.subprocess = __import__("subprocess")
    assert steer._run_plot_commands(["true", "true"], n_processes, strict=True) == []
    marker = tmp_path / "ran"
    commands = ["false", f"touch {marker}", "exit 3"]
    with pytest.raises(RuntimeError, match="2 of 3 plotting commands failed"):
        steer._run_plot_commands(commands, n_processes, strict=True)
    assert marker.exists(), "the commands after a failure must still run"
    marker.unlink()
    failed = steer._run_plot_commands(commands, n_processes)
    assert [code for _cmd, code in failed] == [1, 3]
    assert marker.exists()


def test_a_run_without_histograms_is_an_error_when_strict(steer, workspace):
    steer.subprocess = Recorder()
    for f in (workspace.out / "histograms_per_run" / "osc" / "Run0002" / "histograms").iterdir():
        f.unlink()
    _stages(steer, workspace, "merge")
    with pytest.raises(FileNotFoundError, match="No histograms to merge for osc/Run0002"):
        steer.main(strict=True)


def test_a_run_without_histograms_is_skipped_otherwise(steer, workspace):
    recorder = Recorder()
    steer.subprocess = recorder
    for f in (workspace.out / "histograms_per_run" / "osc" / "Run0002" / "histograms").iterdir():
        f.unlink()
    _stages(steer, workspace, "merge")
    steer.main()
    merged = [Path(c[c.index("-f") + 1]).name for c in recorder.commands]
    assert merged == ["histograms_PbPb_Run0001_5020.root", "histograms_pp_Run0003_5020.root"]


def test_an_absent_run_directory_is_an_error_when_strict(steer, workspace):
    steer.subprocess = Recorder()
    shutil.rmtree(workspace.out / "histograms_per_run" / "osc" / "Run0002")
    _stages(steer, workspace, "merge")
    with pytest.raises(FileNotFoundError, match="No output directory for osc/Run0002"):
        steer.main(strict=True)


def test_an_absent_run_directory_is_skipped_with_a_warning_otherwise(steer, workspace, caplog):
    recorder = Recorder()
    steer.subprocess = recorder
    shutil.rmtree(workspace.out / "histograms_per_run" / "osc" / "Run0002")
    _stages(steer, workspace, "merge")
    with caplog.at_level(logging.WARNING):
        steer.main()
    merged = [Path(c[c.index("-f") + 1]).name for c in recorder.commands]
    assert merged == ["histograms_PbPb_Run0001_5020.root", "histograms_pp_Run0003_5020.root"]
    assert "No output directory for osc/Run0002" in caplog.text


def _two_design_points(steer, workspace, recorder):
    """Merge and aggregate with Run0002 moved to design point 4, so the AA plot stage has two commands."""
    info = workspace.out / "run_info" / "osc" / "Run0002" / "Run0002_info.yaml"
    run = yaml.safe_load(info.read_text())
    run["parametrization"]["design_point_index"] = 4
    info.write_text(yaml.safe_dump(run))
    steer.subprocess = recorder
    _stages(steer, workspace, "merge", "aggregate")
    steer.main(strict=True)


def test_a_failed_aa_plot_is_logged_and_the_export_still_runs_otherwise(steer, workspace, caplog):
    failing = workspace.out / "plot" / "5020_PbPb_exponential" / "4"
    recorder = Recorder(fail=(str(failing),))
    _two_design_points(steer, workspace, recorder)
    recorder.commands.clear()
    _stages(steer, workspace, "plot", "export")
    with caplog.at_level(logging.WARNING):
        steer.main()
    outputs = [c[c.index("-o") + 1] for c in recorder.commands if "-r" in c]
    assert sorted(Path(o).name for o in outputs) == ["3", "4"], "both design points are plotted"
    assert "1 of 2 plotting commands failed" in caplog.text
    assert str(failing) in caplog.text
    assert (workspace.out / "tables" / "Prediction").is_dir(), "the export stage ran after the failed plot"


def test_a_failed_aa_plot_stops_before_the_export_when_strict(steer, workspace):
    failing = workspace.out / "plot" / "5020_PbPb_exponential" / "4"
    recorder = Recorder(fail=(str(failing),))
    _two_design_points(steer, workspace, recorder)
    _stages(steer, workspace, "plot", "export")
    with pytest.raises(RuntimeError, match="1 of 2 plotting commands failed"):
        steer.main(strict=True)
    assert not (workspace.out / "tables").exists()
