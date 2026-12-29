"""Tests for the TOML workflow configuration and runner."""

import re
import textwrap
import threading
from pathlib import Path

import pytest

from jorek_postproc import workflow as wf_mod
from jorek_postproc.io import read_boundary_file
from jorek_postproc.jorek_runner import PostprocResult
from jorek_postproc.workflow import (
    WorkflowConfigError,
    build_processing_config,
    load_workflow,
    normalize_timesteps,
    run_workflow,
    workflow_cli,
)


def _write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "workflow.toml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


class TestNormalizeTimesteps:
    def test_list_and_dedup(self):
        assert normalize_timesteps([4200, "4200", 4650]) == ["004200", "004650"]

    def test_range_string(self):
        assert normalize_timesteps("4200:4650:150") == [
            "004200",
            "004350",
            "004500",
            "004650",
        ]

    def test_range_inclusive_stop(self):
        assert normalize_timesteps("4200:4202") == ["004200", "004201", "004202"]

    def test_comma_and_space_separated_string(self):
        assert normalize_timesteps("4200, 4650 5000") == ["004200", "004650", "005000"]

    def test_invalid_ranges(self):
        with pytest.raises(WorkflowConfigError):
            normalize_timesteps("4650:4200")
        with pytest.raises(WorkflowConfigError):
            normalize_timesteps("4200:4650:0")
        with pytest.raises(WorkflowConfigError):
            normalize_timesteps(True)


class TestLoadWorkflow:
    def test_load_minimal(self, tmp_path):
        (tmp_path / "data.dat").write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [project]
            device = "EHL2"
            output_dir = "out"

            [defaults]
            log_norm = true

            [[tasks]]
            name = "t1"
            type = "standard"
            timesteps = [4200, 4650]
            boundary_file = "data.dat"
            overall = true
            """,
        )
        wf = load_workflow(path)
        assert wf.project["device"] == "EHL2"
        assert wf.defaults["log_norm"] is True
        assert len(wf.tasks) == 1
        assert wf.tasks[0]["name"] == "t1"
        assert wf.base_dir == tmp_path.resolve()

    def test_unknown_top_level_key(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [project]
            device = "EXL50U"
            typo_section = true
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_unknown_task_key(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t1"
            type = "standard"
            timesteps = [4200]
            boundary_file = "data.dat"
            unknown_option = true
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_duplicate_task_names(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "same"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"

            [[tasks]]
            name = "same"
            type = "plot_set"
            timesteps = [4650]
            boundary_file = "data.dat"
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_invalid_task_type(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t1"
            type = "not_a_type"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_plot_task_requires_data_source(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_plot_task_with_postproc_switch_needs_no_boundary_file(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            use_jorek2_postproc = true
            """,
        )
        wf = load_workflow(path)
        assert wf.tasks[0]["use_jorek2_postproc"] is True

    def test_postproc_task_requires_commands(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "pp"
            type = "jorek2_postproc"
            timesteps = [4200]
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_postproc_body_requires_timesteps(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "pp"
            type = "jorek2_postproc"
            body = ["fluxsurfaces"]
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_enabled_must_be_bool(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            enabled = "yes"
            """,
        )
        with pytest.raises(WorkflowConfigError):
            load_workflow(path)

    def test_parallel_workers_validation(self, tmp_path):
        for raw_value in ("0", "-1", "true", '"2"', "1.5"):
            path = _write_config(
                tmp_path,
                """
                [jorek2_postproc]
                parallel_workers = {}

                [[tasks]]
                name = "t"
                type = "plot_set"
                timesteps = [4200]
                boundary_file = "data.dat"
                """.format(raw_value),
            )
            with pytest.raises(WorkflowConfigError):
                load_workflow(path)

        path = _write_config(
            tmp_path,
            """
            [jorek2_postproc]
            parallel_workers = 4
            omp_num_threads = 2

            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        assert wf.postproc["parallel_workers"] == 4
        assert wf.postproc["omp_num_threads"] == 2

    def test_omp_num_threads_validation(self, tmp_path):
        for body in (
            "[jorek2_postproc]\nomp_num_threads = 0\n",
            '[[tasks]]\nname = "t"\ntype = "plot_set"\ntimesteps = [4200]\n'
            'boundary_file = "data.dat"\npostproc = { omp_num_threads = false }\n',
        ):
            path = _write_config(
                tmp_path,
                body
                + '\n[[tasks]]\nname = "t2"\ntype = "plot_set"\ntimesteps = [4200]\n'
                'boundary_file = "data.dat"\n',
            )
            with pytest.raises(WorkflowConfigError):
                load_workflow(path)

    def test_data_names_validation(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            data_names = ["heatF_total", "heatF_tot_cd", "heatF_tot_cv"]
            """,
        )
        wf = load_workflow(path)
        assert wf.tasks[0]["data_names"] == [
            "heatF_total",
            "heatF_tot_cd",
            "heatF_tot_cv",
        ]

        bad_bodies = [
            """
            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            data_name = "a"
            data_names = ["b"]
            """,
            """
            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            data_names = []
            """,
            """
            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            data_names = ["a", 1]
            """,
        ]
        for body in bad_bodies:
            bad_path = _write_config(tmp_path, body)
            with pytest.raises(WorkflowConfigError):
                load_workflow(bad_path)

    def test_data_name_list_and_default_override(self, tmp_path):
        path = _write_config(
            tmp_path,
            """
            [defaults]
            data_name = "default_quantity"

            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            data_name = ["a", "b", "a"]
            """,
        )
        wf = load_workflow(path)
        merged = wf_mod._merged_task(wf, wf.tasks[0])
        assert wf_mod._task_data_names(merged) == ["a", "b"]

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_workflow(tmp_path / "nope.toml")


class TestBoundaryExpressions:
    def test_default_omits_theta_with_arc_length(self):
        expected = ["R", "Z", "phi", "Psi_N", "heatF_tot_cd"]
        assert wf_mod._boundary_expressions(
            {"use_arc_length": True}, {}, "heatF_tot_cd"
        ) == expected
        assert wf_mod._boundary_expressions({}, {}, "heatF_tot_cd") == expected

    def test_theta_mode_adds_theta(self):
        assert wf_mod._boundary_expressions(
            {"use_arc_length": False}, {}, "heatF_tot_cd"
        ) == ["R", "Z", "phi", "theta", "Psi_N", "heatF_tot_cd"]
        assert wf_mod._boundary_expressions(
            {"use_arc_length": False}, {"expressions": ["R", "Z"]}, "q"
        ) == ["R", "Z", "theta", "q"]

    def test_explicit_expressions_respected(self):
        assert wf_mod._boundary_expressions(
            {"use_arc_length": True}, {"expressions": ["R", "Z", "theta"]}, "q"
        ) == ["R", "Z", "theta", "q"]

    def test_multiple_data_names(self):
        assert wf_mod._boundary_expressions(
            {"use_arc_length": True}, {}, ["heatF_total", "heatF_tot_cd"]
        ) == ["R", "Z", "phi", "Psi_N", "heatF_total", "heatF_tot_cd"]
        assert wf_mod._boundary_expressions(
            {"use_arc_length": False}, {}, ["a", "b"]
        ) == ["R", "Z", "phi", "theta", "Psi_N", "a", "b"]


class TestParallelHelpers:
    def test_split_timesteps_contiguous(self):
        chunks = wf_mod._split_timesteps(
            ["004203", "004200", "004201", "004202"], 2
        )
        assert chunks == [["004200", "004201"], ["004202", "004203"]]
        assert wf_mod._split_timesteps(["004200"], 4) == [["004200"]]
        assert wf_mod._split_timesteps(["004200", "004201", "004202"], 2) == [
            ["004200", "004201"],
            ["004202"],
        ]


def _parse_for_steps(script_text):
    """Extract expanded timesteps from a generated postproc script."""
    steps = []
    for line in script_text.splitlines():
        line = line.strip()
        match = re.match(r"for step (\d+) to (\d+) by (\d+) do$", line)
        if match:
            start, stop, inc = [int(value) for value in match.groups()]
            steps.extend(range(start, stop + 1, inc))
            continue
        match = re.match(r"for step (\d+) do$", line)
        if match:
            steps.append(int(match.group(1)))
    return steps


class TestParallelExecution:
    def test_parallel_boundary_generation_splits_and_merges(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "run").mkdir()
        path = _write_config(
            tmp_path,
            """
            [project]
            output_dir = "out"

            [jorek2_postproc]
            run_dir = "run"
            parallel_workers = 2
            omp_num_threads = 1

            [[tasks]]
            name = "heatflux"
            type = "plot_set"
            timesteps = [4200, 4201, 4202, 4203]
            data_name = "heatF_tot_cd"
            use_jorek2_postproc = true
            """,
        )
        wf = load_workflow(path)
        barrier = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        calls = []

        def fake_run(script_text, run_dir, **kwargs):
            # 若两个分块未并发启动，barrier 会超时抛错，测试失败
            barrier.wait()
            postproc_line = next(
                line
                for line in script_text.splitlines()
                if line.startswith("set_postproc_dir ")
            )
            postproc_dir = Path(postproc_line.split(None, 1)[1])
            steps = _parse_for_steps(script_text)
            with lock:
                calls.append((steps, kwargs.get("extra_env")))
            script_path = kwargs.get("script_path")
            if script_path:
                Path(script_path).parent.mkdir(parents=True, exist_ok=True)
                Path(script_path).write_text(script_text, encoding="utf-8")
            postproc_dir.mkdir(parents=True, exist_ok=True)
            output = postproc_dir / "boundary_quantities_s{}.dat".format(steps[0])
            lines = ["# R Z phi theta heatF_tot_cd"]
            for step in steps:
                lines.append(
                    "# time step #{:06d},  t_now = {:f}".format(step, float(step))
                )
                lines.append("1.0 2.0 0.0 0.0 {:f}".format(float(step)))
            output.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return PostprocResult(
                returncode=0,
                script_path=script_path,
                log_path=kwargs.get("log_path"),
            )

        captured = {}
        monkeypatch.setattr(
            wf_mod, "find_postproc_binary", lambda *a, **k: "/fake/postproc"
        )
        monkeypatch.setattr(wf_mod, "run_command_script", fake_run)
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda conf, task_type: captured.update(
                {"conf": conf, "task_type": task_type}
            ),
        )

        assert run_workflow(wf) == 0
        assert sorted(call[0] for call in calls) == [[4200, 4201], [4202, 4203]]
        assert all(call[1] == {"OMP_NUM_THREADS": "1"} for call in calls)

        merged = tmp_path / "out" / "heatflux" / "boundary_quantities_merged.dat"
        assert Path(captured["conf"].file_path) == merged
        assert captured["task_type"] == "plot_set"
        col_names, blocks, t_mapping = read_boundary_file(str(merged))
        assert col_names == ["R", "Z", "phi", "theta", "heatF_tot_cd"]
        assert set(blocks) == {"004200", "004201", "004202", "004203"}
        assert t_mapping["004203"] == pytest.approx(4203.0)

        chunk_root = tmp_path / "out" / "heatflux" / "jorek2_postproc"
        assert (chunk_root / "chunk_0" / "postproc_heatflux.txt").is_file()
        assert (chunk_root / "chunk_1" / "postproc_heatflux.txt").is_file()

    def test_parallel_standalone_postproc_uses_isolated_dir(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "run").mkdir()
        path = _write_config(
            tmp_path,
            """
            [project]
            output_dir = "out"

            [jorek2_postproc]
            run_dir = "run"
            postproc_dir = "postproc"
            parallel_workers = 2

            [[tasks]]
            name = "pp"
            type = "jorek2_postproc"
            timesteps = [4200]
            setup = ["set surfaces 100"]
            body = ["fluxsurfaces"]
            """,
        )
        wf = load_workflow(path)
        scripts = []

        def fake_run(script_text, run_dir, **kwargs):
            scripts.append(script_text)
            return PostprocResult(
                returncode=0,
                script_path=kwargs.get("script_path"),
                log_path=kwargs.get("log_path"),
            )

        monkeypatch.setattr(
            wf_mod, "find_postproc_binary", lambda *a, **k: "/fake/postproc"
        )
        monkeypatch.setattr(wf_mod, "run_command_script", fake_run)

        assert run_workflow(wf) == 0
        assert len(scripts) == 1
        assert (
            "set_postproc_dir {}".format(
                tmp_path / "out" / "pp" / "jorek2_postproc"
            )
            in scripts[0]
        )

    def test_parallel_skips_disabled_and_runs_plain_plot(
        self, tmp_path, monkeypatch, capsys
    ):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [jorek2_postproc]
            run_dir = "run"
            parallel_workers = 2

            [[tasks]]
            name = "off"
            type = "plot_set"
            enabled = false
            timesteps = [4200]
            use_jorek2_postproc = true

            [[tasks]]
            name = "plain"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        seen = []
        monkeypatch.setattr(
            wf_mod,
            "run_command_script",
            lambda *a, **k: pytest.fail("禁用任务的 postproc 不应执行"),
        )
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda conf, task_type: seen.append(Path(conf.output_dir).name),
        )

        assert run_workflow(wf) == 0
        assert seen == ["plain"]
        assert "[SKIP] off" in capsys.readouterr().out

    def test_parallel_dry_run_does_not_execute(self, tmp_path, monkeypatch):
        path = _write_config(
            tmp_path,
            """
            [jorek2_postproc]
            run_dir = "run"
            parallel_workers = 2

            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            use_jorek2_postproc = true
            """,
        )
        wf = load_workflow(path)
        monkeypatch.setattr(
            wf_mod,
            "run_command_script",
            lambda *a, **k: pytest.fail("dry-run 不应执行 postproc"),
        )
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda *a, **k: pytest.fail("dry-run 不应执行绘图"),
        )
        assert run_workflow(wf, dry_run=True) == 0


class TestBuildProcessingConfig:
    def test_mapping_from_defaults_and_task(self, tmp_path):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [project]
            device = "ITER"
            output_dir = "out"

            [defaults]
            log_norm = true
            find_max = true
            dpi = 150

            [[tasks]]
            name = "t"
            type = "standard"
            timesteps = "4200:4650:450"
            data_name = "heatF_tot_cd"
            boundary_file = "data.dat"
            dim = "3d"
            overall = true
            limits = [1e5, 3e8]
            plot_scatter = true
            xpoints = [1.0, -0.5, 1.0, 0.5]
            use_jorek_h5 = { time = 4200, plane = 9, field = "rho" }
            """,
        )
        wf = load_workflow(path)
        merged = wf_mod._merged_task(wf, wf.tasks[0])
        conf = build_processing_config(wf, merged, data_file, tmp_path / "out")
        assert conf.mode == "standard"
        assert conf.dim == "3d"
        assert conf.device == "ITER"
        assert conf.timesteps == ["004200", "004650"]
        assert conf.log_norm is True
        assert conf.find_max is True
        assert conf.dpi == 150
        assert conf.plot_surface is False
        assert conf.plot_overall is True
        assert conf.data_limits == [1e5, 3e8]
        assert conf.iplane == 9
        assert conf.field == "rho"
        assert conf.use_jorek_h5 == "4200"
        assert conf.xpoints == [1.0, -0.5, 1.0, 0.5]

    def test_plot_surface_and_scatter_conflict(self, tmp_path):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t"
            type = "standard"
            timesteps = [4200]
            boundary_file = "data.dat"
            plot_surface = true
            plot_scatter = true
            """,
        )
        wf = load_workflow(path)
        merged = wf_mod._merged_task(wf, wf.tasks[0])
        with pytest.raises(WorkflowConfigError):
            build_processing_config(wf, merged, data_file, tmp_path / "out")

    def test_build_processing_config_selects_data_name(self, tmp_path):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "multi"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            data_names = ["heatF_total", "heatF_tot_cd"]
            """,
        )
        wf = load_workflow(path)
        merged = wf_mod._merged_task(wf, wf.tasks[0])
        conf_default = build_processing_config(wf, merged, data_file, tmp_path / "out")
        assert conf_default.data_name == "heatF_total"
        conf_cd = build_processing_config(
            wf,
            merged,
            data_file,
            tmp_path / "out" / "heatF_tot_cd",
            data_name="heatF_tot_cd",
        )
        assert conf_cd.data_name == "heatF_tot_cd"
        assert Path(conf_cd.output_dir) == tmp_path / "out" / "heatF_tot_cd"

    def test_use_arc_length_default_true_and_override(self, tmp_path):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        merged = wf_mod._merged_task(wf, wf.tasks[0])
        conf = build_processing_config(wf, merged, data_file, tmp_path / "out")
        assert conf.use_arc_length is True

        path2 = tmp_path / "workflow2.toml"
        path2.write_text(
            textwrap.dedent(
                """
                [[tasks]]
                name = "t"
                type = "plot_set"
                timesteps = [4200]
                boundary_file = "data.dat"
                use_arc_length = false
                """
            ),
            encoding="utf-8",
        )
        wf2 = load_workflow(path2)
        merged2 = wf_mod._merged_task(wf2, wf2.tasks[0])
        conf2 = build_processing_config(wf2, merged2, data_file, tmp_path / "out")
        assert conf2.use_arc_length is False

    def test_energy_impact_defaults_to_2d(self, tmp_path):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "ei"
            type = "energy_impact"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        merged = wf_mod._merged_task(wf, wf.tasks[0])
        conf = build_processing_config(wf, merged, data_file, tmp_path / "out")
        assert conf.mode == "energy_impact"
        assert conf.energy_impact is True
        assert conf.dim == "2d"
        assert conf.plot_surface is False


class TestRunWorkflow:
    def test_dry_run_does_not_execute(self, tmp_path, monkeypatch):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "plot2d"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        called = []
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda conf, task_type: called.append((conf, task_type)),
        )
        assert run_workflow(wf, dry_run=True) == 0
        assert called == []

    def test_use_jorek2_postproc_generates_data_then_plots(self, tmp_path, monkeypatch):
        run_dir = tmp_path / "run"
        (run_dir / "postproc").mkdir(parents=True)
        path = _write_config(
            tmp_path,
            """
            [jorek2_postproc]
            run_dir = "run"
            postproc_dir = "postproc"
            boundary_args = ["-3.1415", "3.1415", "64"]

            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            data_name = "heatF_tot_cd"
            use_jorek2_postproc = true
            """,
        )
        wf = load_workflow(path)

        scripts = []
        captured = {}

        def fake_run(script_text, run_dir, **kwargs):
            scripts.append(script_text)
            script_path = kwargs.get("script_path")
            if script_path:
                Path(script_path).parent.mkdir(parents=True, exist_ok=True)
                Path(script_path).write_text(script_text, encoding="utf-8")
            output = Path(run_dir) / "postproc" / "boundary_quantities_s04200.dat"
            output.write_text("# dummy\n", encoding="utf-8")
            return PostprocResult(
                returncode=0,
                script_path=script_path,
                log_path=kwargs.get("log_path"),
            )

        def fake_execute(conf, task_type):
            captured["conf"] = conf
            captured["task_type"] = task_type

        monkeypatch.setattr(wf_mod, "find_postproc_binary", lambda *a, **k: "/fake/jorek2_postproc")
        monkeypatch.setattr(wf_mod, "run_command_script", fake_run)
        monkeypatch.setattr(wf_mod, "_execute_plot_task", fake_execute)

        assert run_workflow(wf) == 0
        assert len(scripts) == 1
        assert "expressions R Z phi Psi_N heatF_tot_cd" in scripts[0]
        assert "boundary_quantities -3.1415 3.1415 64" in scripts[0]
        assert "for step 4200 do" in scripts[0]
        assert captured["task_type"] == "plot_set"
        assert Path(captured["conf"].file_path).name == "boundary_quantities_s04200.dat"
        assert (tmp_path / "workflow_output" / "t1" / "postproc_t1.txt").is_file()

    def test_multi_data_names_single_postproc_and_separate_outputs(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "run").mkdir()
        path = _write_config(
            tmp_path,
            """
            [project]
            output_dir = "out"

            [jorek2_postproc]
            run_dir = "run"

            [[tasks]]
            name = "multi"
            type = "plot_set"
            timesteps = [4200]
            data_names = ["heatF_total", "heatF_tot_cd", "heatF_tot_cv"]
            use_jorek2_postproc = true
            """,
        )
        wf = load_workflow(path)
        scripts = []

        def fake_run(script_text, run_dir, **kwargs):
            scripts.append(script_text)
            postproc_line = next(
                line
                for line in script_text.splitlines()
                if line.startswith("set_postproc_dir ")
            )
            postproc_dir = Path(postproc_line.split(None, 1)[1])
            if not postproc_dir.is_absolute():
                postproc_dir = Path(run_dir) / postproc_dir
            postproc_dir.mkdir(parents=True, exist_ok=True)
            output = postproc_dir / "boundary_quantities_s004200.dat"
            output.write_text(
                "# R Z phi Psi_N heatF_total heatF_tot_cd heatF_tot_cv\n"
                "# time step #004200,  t_now =   1.000000E+00\n"
                "1.0 2.0 0.0 1.0 10.0 20.0 30.0\n",
                encoding="utf-8",
            )
            script_path = kwargs.get("script_path")
            if script_path:
                Path(script_path).parent.mkdir(parents=True, exist_ok=True)
                Path(script_path).write_text(script_text, encoding="utf-8")
            return PostprocResult(
                returncode=0,
                script_path=script_path,
                log_path=kwargs.get("log_path"),
            )

        captured = []
        monkeypatch.setattr(
            wf_mod, "find_postproc_binary", lambda *a, **k: "/fake/postproc"
        )
        monkeypatch.setattr(wf_mod, "run_command_script", fake_run)
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda conf, task_type: captured.append((conf, task_type)),
        )

        assert run_workflow(wf) == 0
        assert len(scripts) == 1
        assert (
            "expressions R Z phi Psi_N heatF_total heatF_tot_cd heatF_tot_cv"
            in scripts[0]
        )
        assert [conf.data_name for conf, _ in captured] == [
            "heatF_total",
            "heatF_tot_cd",
            "heatF_tot_cv",
        ]
        out_root = tmp_path / "out" / "multi"
        assert [Path(conf.output_dir) for conf, _ in captured] == [
            out_root / "heatF_total",
            out_root / "heatF_tot_cd",
            out_root / "heatF_tot_cv",
        ]
        boundary_paths = {conf.file_path for conf, _ in captured}
        assert len(boundary_paths) == 1
        assert Path(next(iter(boundary_paths))).name == "boundary_quantities_s004200.dat"

    def test_existing_boundary_file_is_used_without_postproc(self, tmp_path, monkeypatch):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [project]
            output_dir = "results"

            [[tasks]]
            name = "s3d"
            type = "standard"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        captured = {}

        def fake_execute(conf, task_type):
            captured["conf"] = conf

        monkeypatch.setattr(wf_mod, "run_command_script", lambda *a, **k: pytest.fail("postproc 不应被调用"))
        monkeypatch.setattr(wf_mod, "_execute_plot_task", fake_execute)

        assert run_workflow(wf) == 0
        conf = captured["conf"]
        assert Path(conf.file_path) == data_file.resolve()
        assert Path(conf.output_dir) == (tmp_path / "results" / "s3d").resolve()

    def test_only_filters_tasks(self, tmp_path, monkeypatch):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "a"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"

            [[tasks]]
            name = "b"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        seen = []
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda conf, task_type: seen.append(Path(conf.output_dir).name),
        )
        assert run_workflow(wf, only=["b"]) == 0
        assert seen == ["b"]

        with pytest.raises(WorkflowConfigError):
            run_workflow(wf, only=["missing"])

    def test_emit_only_writes_postproc_script(self, tmp_path, monkeypatch):
        path = _write_config(
            tmp_path,
            """
            [jorek2_postproc]
            run_dir = "not_run_yet"
            boundary_args = "0.d0 6.28 32"

            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            use_jorek2_postproc = true
            """,
        )
        wf = load_workflow(path)
        monkeypatch.setattr(
            wf_mod,
            "run_command_script",
            lambda *a, **k: pytest.fail("emit-only 不应执行 postproc"),
        )
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda *a, **k: pytest.fail("emit-only 不应执行绘图"),
        )

        assert run_workflow(wf, emit_only=True) == 0
        script_path = tmp_path / "workflow_output" / "t1" / "postproc_t1.txt"
        assert script_path.is_file()
        text = script_path.read_text(encoding="utf-8")
        assert "boundary_quantities 0.d0 6.28 32" in text

    def test_standalone_postproc_task(self, tmp_path, monkeypatch):
        path = _write_config(
            tmp_path,
            """
            [jorek2_postproc]
            run_dir = "run"

            [[tasks]]
            name = "pp"
            type = "jorek2_postproc"
            timesteps = [4200]
            postproc_dir = "postproc_custom"
            setup = ["set surfaces 100"]
            body = ["fluxsurfaces"]
            """,
        )
        wf = load_workflow(path)
        scripts = []

        def fake_run(script_text, run_dir, **kwargs):
            scripts.append(script_text)
            return PostprocResult(
                returncode=0,
                script_path=kwargs.get("script_path"),
                log_path=kwargs.get("log_path"),
            )

        monkeypatch.setattr(wf_mod, "find_postproc_binary", lambda *a, **k: "/fake/postproc")
        monkeypatch.setattr(wf_mod, "run_command_script", fake_run)

        assert run_workflow(wf) == 0
        assert len(scripts) == 1
        lines = scripts[0].splitlines()
        assert "set_postproc_dir postproc_custom" in lines
        assert lines.index("set surfaces 100") < lines.index("for step 4200 do") < lines.index("  fluxsurfaces")

    def test_disabled_task_is_skipped(self, tmp_path, monkeypatch, capsys):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "disabled_plot"
            type = "plot_set"
            enabled = false
            timesteps = [4200]
            boundary_file = "data.dat"

            [[tasks]]
            name = "disabled_postproc"
            type = "jorek2_postproc"
            enabled = false
            timesteps = [4200]
            body = ["fluxsurfaces"]

            [[tasks]]
            name = "active_plot"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        wf = load_workflow(path)
        seen = []
        monkeypatch.setattr(
            wf_mod,
            "run_command_script",
            lambda *a, **k: pytest.fail("禁用的 postproc 任务不应执行"),
        )
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda conf, task_type: seen.append(Path(conf.output_dir).name),
        )

        assert run_workflow(wf) == 0
        assert seen == ["active_plot"]
        out = capsys.readouterr().out
        assert "[SKIP] disabled_plot" in out
        assert "[SKIP] disabled_postproc" in out
        assert "[OK] active_plot" in out

        seen.clear()
        assert run_workflow(wf, only=["disabled_plot"]) == 0
        assert seen == []

    def test_missing_boundary_file_fails_task(self, tmp_path, monkeypatch):
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "t1"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "missing.dat"
            """,
        )
        wf = load_workflow(path)
        monkeypatch.setattr(
            wf_mod,
            "_execute_plot_task",
            lambda *a, **k: pytest.fail("文件不存在时不应绘图"),
        )
        assert run_workflow(wf) == 1


class TestWorkflowCli:
    def test_list(self, tmp_path, capsys):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "plot2d"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        assert workflow_cli([str(path), "--list"]) == 0
        out = capsys.readouterr().out
        assert "plot2d" in out
        assert "004200" in out

    def test_dry_run_cli(self, tmp_path):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "plot2d"
            type = "plot_set"
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        assert workflow_cli([str(path), "--dry-run"]) == 0

    def test_list_marks_disabled(self, tmp_path, capsys):
        data_file = tmp_path / "data.dat"
        data_file.write_text("", encoding="utf-8")
        path = _write_config(
            tmp_path,
            """
            [[tasks]]
            name = "off_task"
            type = "plot_set"
            enabled = false
            timesteps = [4200]
            boundary_file = "data.dat"
            """,
        )
        assert workflow_cli([str(path), "--list"]) == 0
        assert "[disabled]" in capsys.readouterr().out

    def test_missing_config_returns_error(self, tmp_path):
        assert workflow_cli([str(tmp_path / "missing.toml")]) == 1
