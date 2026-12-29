"""Tests for the jorek2_postproc wrapper helpers."""

import os
import stat
import time
from pathlib import Path

import pytest

from jorek_postproc.io import read_boundary_file
from jorek_postproc.jorek_runner import (
    PostprocError,
    build_boundary_quantities_script,
    build_command_script,
    build_for_loop_header,
    default_boundary_expressions,
    find_boundary_output,
    find_postproc_binary,
    merge_boundary_quantity_files,
    normalize_steps,
    run_command_script,
)


def _make_fake_binary(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    mode = path.stat().st_mode
    path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestScriptGeneration:
    def test_normalize_steps_and_loop_header(self):
        assert normalize_steps(["004200", 4650, 4200]) == [4200, 4650]
        assert build_for_loop_header([4200]) == "for step 4200 do"
        assert build_for_loop_header([4200, 4650]) == "for step 4200 to 4650 by 450 do"
        assert build_for_loop_header([4200, 4400, 4650]) == "for step 4200 to 4650 do"
        with pytest.raises(ValueError):
            build_for_loop_header([])

    def test_build_command_script_full(self):
        script = build_command_script(
            setup=["set surfaces 100", "expressions Psi_N T"],
            body="four2d\n",
            timesteps=[4200, 4650],
            namelist="input",
            units="jorek",
            postproc_dir="postproc_fourier",
        )
        assert script.splitlines() == [
            "namelist input",
            "jorek-units",
            "set_postproc_dir postproc_fourier",
            "set surfaces 100",
            "expressions Psi_N T",
            "for step 4200 to 4650 by 450 do",
            "  four2d",
            "done",
            "exit",
        ]

    def test_build_command_script_units(self):
        si_script = build_command_script(units="si", add_exit=False)
        assert "si-units" in si_script.splitlines()
        assert "exit" not in si_script.splitlines()

        none_script = build_command_script(units="none")
        assert "jorek-units" not in none_script.splitlines()
        assert "si-units" not in none_script.splitlines()

        with pytest.raises(ValueError):
            build_command_script(units="cgs")

    def test_build_command_script_body_without_timesteps(self):
        script = build_command_script(body=["params"], timesteps=None)
        assert "for step" not in script
        assert "params" in script.splitlines()

    def test_build_boundary_quantities_script(self):
        script = build_boundary_quantities_script(
            expressions=default_boundary_expressions("heatF_tot_cd"),
            timesteps=[4200],
            nsub_bnd=4,
            boundary_args=["-3.1415", "3.1415", "64"],
        )
        lines = script.splitlines()
        assert lines[0] == "namelist input"
        assert "set nsub_bnd 4" in lines
        assert "  expressions R Z phi Psi_N heatF_tot_cd" in lines
        assert "  boundary_quantities -3.1415 3.1415 64" in lines
        assert "for step 4200 do" in lines

        theta_script = build_boundary_quantities_script(
            expressions=default_boundary_expressions(
                "heatF_tot_cd", use_arc_length=False
            ),
            timesteps=[4200],
        )
        assert "  expressions R Z phi theta Psi_N heatF_tot_cd" in theta_script.splitlines()

        no_args = build_boundary_quantities_script(
            expressions=["R", "Z"],
            timesteps=[4200],
            boundary_args="",
        )
        assert "  boundary_quantities" in no_args.splitlines()


class TestFindBinary:
    def test_explicit_binary(self, tmp_path):
        fake = _make_fake_binary(tmp_path / "jorek2_postproc", "exit 0\n")
        assert find_postproc_binary(fake) == str(fake.resolve())

    def test_missing_explicit_binary(self, tmp_path):
        with pytest.raises(PostprocError):
            find_postproc_binary(tmp_path / "does_not_exist")

    def test_env_binary(self, tmp_path, monkeypatch):
        fake = _make_fake_binary(tmp_path / "postproc_env", "exit 0\n")
        monkeypatch.setenv("JOREK2_POSTPROC", str(fake))
        assert find_postproc_binary() == str(fake.resolve())


class TestRunCommandScript:
    def test_runs_fake_binary_and_writes_log(self, tmp_path):
        fake = _make_fake_binary(
            tmp_path / "fake_postproc",
            'input_data=$(cat)\necho "cwd=$(pwd)"\necho "got $(echo "$input_data" | head -1)"\n',
        )
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        script_path = tmp_path / "out" / "cmd.txt"
        log_path = tmp_path / "out" / "cmd.log"

        result = run_command_script(
            "namelist input\nexit\n",
            run_dir=run_dir,
            binary=fake,
            script_path=script_path,
            log_path=log_path,
        )

        assert result.returncode == 0
        assert script_path.read_text(encoding="utf-8") == "namelist input\nexit\n"
        log_text = log_path.read_text(encoding="utf-8")
        assert "cwd={}".format(run_dir.resolve()) in log_text
        assert "got namelist input" in log_text

    def test_failure_raises_with_log(self, tmp_path):
        fake = _make_fake_binary(
            tmp_path / "failing_postproc",
            'cat > /dev/null\necho "something went wrong" >&2\nexit 3\n',
        )
        log_path = tmp_path / "fail.log"
        with pytest.raises(PostprocError) as exc_info:
            run_command_script(
                "exit\n",
                run_dir=tmp_path,
                binary=fake,
                log_path=log_path,
            )
        assert "返回码 3" in str(exc_info.value)
        assert "something went wrong" in log_path.read_text(encoding="utf-8")

    def test_emit_only_needs_no_binary(self, tmp_path):
        script_path = tmp_path / "cmd.txt"
        result = run_command_script(
            "exit\n",
            run_dir=tmp_path / "missing_run_dir",
            binary=None,
            script_path=script_path,
            emit_only=True,
        )
        assert result.emitted_only is True
        assert result.returncode is None
        assert script_path.read_text(encoding="utf-8") == "exit\n"

    def test_timeout(self, tmp_path):
        fake = _make_fake_binary(tmp_path / "slow_postproc", "sleep 2\n")
        with pytest.raises(PostprocError):
            run_command_script(
                "exit\n",
                run_dir=tmp_path,
                binary=fake,
                timeout=0.2,
            )

    def test_extra_env_passed_to_subprocess(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        fake = _make_fake_binary(
            tmp_path / "env_postproc",
            'cat > /dev/null\necho "omp=${OMP_NUM_THREADS:-unset}"\n',
        )
        result = run_command_script(
            "exit\n",
            run_dir=tmp_path,
            binary=fake,
            extra_env={"OMP_NUM_THREADS": "3"},
        )
        assert "omp=3" in result.stdout

        default_result = run_command_script(
            "exit\n",
            run_dir=tmp_path,
            binary=fake,
        )
        assert "omp=unset" in default_result.stdout


class TestMergeBoundaryFiles:
    def test_merge_drops_repeated_headers(self, tmp_path):
        first = tmp_path / "boundary_quantities_s004200.dat"
        second = tmp_path / "boundary_quantities_s004201.dat"
        first.write_text(
            "# R Z phi theta heatF_tot_cd\n"
            "# time step #004200,  t_now =   1.000000E+00\n"
            "1.0 1.0 0.0 0.0 10.0\n",
            encoding="utf-8",
        )
        second.write_text(
            "# R Z phi theta heatF_tot_cd\n"
            "# time step #004201,  t_now =   2.000000E+00\n"
            "2.0 2.0 0.5 0.5 20.0\n",
            encoding="utf-8",
        )
        target = tmp_path / "merged.dat"
        result = merge_boundary_quantity_files([first, second], target)
        assert result == str(target)
        text = target.read_text(encoding="utf-8")
        assert text.count("# R Z phi theta heatF_tot_cd") == 1

        col_names, blocks, t_mapping = read_boundary_file(str(target))
        assert col_names == ["R", "Z", "phi", "theta", "heatF_tot_cd"]
        assert set(blocks) == {"004200", "004201"}
        assert blocks["004201"].shape == (1, 5)
        assert t_mapping["004200"] == 1.0
        assert t_mapping["004201"] == 2.0

    def test_merge_requires_existing_files(self, tmp_path):
        with pytest.raises(PostprocError):
            merge_boundary_quantity_files(
                [tmp_path / "missing.dat"], tmp_path / "merged.dat"
            )


class TestFindBoundaryOutput:
    def test_prefers_matching_timestep_and_recent_file(self, tmp_path):
        old = tmp_path / "boundary_quantities_s04200.dat"
        old.write_text("old", encoding="utf-8")
        past = time.time() - 100
        os.utime(old, (past, past))

        other = tmp_path / "boundary_quantities_s09999.dat"
        other.write_text("other", encoding="utf-8")
        os.utime(other, (past, past))

        new = tmp_path / "boundary_quantities_s04200_04650.dat"
        new.write_text("new", encoding="utf-8")

        found = find_boundary_output(tmp_path, timesteps=[4200, 4650], since=past + 50)
        assert found == str(new)

    def test_returns_none_when_missing(self, tmp_path):
        assert find_boundary_output(tmp_path / "nope") is None
        assert find_boundary_output(tmp_path) is None
