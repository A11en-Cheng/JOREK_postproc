"""
Helpers for driving the Fortran ``jorek2_postproc`` post-processing tool.

``jorek2_postproc`` is an interactive command interpreter: it reads one command
per line from stdin (or from a file via ``source <file>``) and executes commands
in the current working directory, where the JOREK namelist and restart files
are expected.  This module converts structured settings into a deterministic
command script, optionally executes the compiled binary, and locates the files
it produces.
"""

import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union


DEFAULT_BASE_EXPRESSIONS = ("R", "Z", "phi", "Psi_N")
DEFAULT_POSTPROC_DIR = "postproc"
DEFAULT_NAMELIST = "input"
DEFAULT_UNITS = "jorek"


class PostprocError(RuntimeError):
    """Raised when ``jorek2_postproc`` cannot be found, fails or times out."""


@dataclass
class PostprocResult:
    """Result of a ``jorek2_postproc`` invocation."""

    returncode: Optional[int]
    stdout: str = ""
    stderr: str = ""
    script_path: Optional[str] = None
    log_path: Optional[str] = None
    emitted_only: bool = False
    command: Optional[List[str]] = None


def resolve_path(path: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Path:
    """Expand ``~`` and resolve relative paths against ``base_dir``."""
    expanded = Path(os.path.expanduser(str(path)))
    if not expanded.is_absolute() and base_dir is not None:
        expanded = Path(os.path.expanduser(str(base_dir))) / expanded
    return expanded.resolve()


def normalize_steps(timesteps: Iterable[Union[int, str]]) -> List[int]:
    """Convert timestep values to sorted, unique integers."""
    steps = set()
    for value in timesteps:
        steps.add(int(str(value).strip()))
    return sorted(steps)


def build_for_loop_header(timesteps: Iterable[Union[int, str]]) -> str:
    """Build the Fortran postproc ``for step ... do`` header for timesteps."""
    steps = normalize_steps(timesteps)
    if not steps:
        raise ValueError("timesteps 不能为空")
    if len(steps) == 1:
        return "for step {} do".format(steps[0])
    differences = {b - a for a, b in zip(steps, steps[1:])}
    if len(differences) == 1:
        increment = differences.pop()
        return "for step {} to {} by {} do".format(steps[0], steps[-1], increment)
    # 非等间隔序列：postproc 的 for 指令只支持范围内步进，这里退化为闭区间
    return "for step {} to {} do".format(steps[0], steps[-1])


def _flatten_command_lines(commands: Optional[Union[str, Sequence[Any]]]) -> List[str]:
    """Normalize a command specification into individual non-empty lines."""
    if commands is None:
        return []
    if isinstance(commands, str):
        return [line.strip() for line in commands.splitlines() if line.strip()]
    if isinstance(commands, (list, tuple)):
        lines = []
        for item in commands:
            if isinstance(item, str):
                for line in item.splitlines():
                    line = line.strip()
                    if line:
                        lines.append(line)
            else:
                lines.append(str(item))
        return lines
    raise ValueError("命令列表必须是字符串或字符串数组: {!r}".format(commands))


def _unit_command(units: Optional[str]) -> Optional[str]:
    if units is None:
        return None
    value = str(units).strip().lower()
    if value in ("", "none", "native", "default"):
        return None
    if value in ("jorek", "jorek-units", "jorek_units"):
        return "jorek-units"
    if value in ("si", "si-units", "si_units"):
        return "si-units"
    raise ValueError("units 只支持 'jorek'、'si' 或 'none'，当前为: {!r}".format(units))


def build_command_script(
    setup: Optional[Union[str, Sequence[Any]]] = None,
    body: Optional[Union[str, Sequence[Any]]] = None,
    timesteps: Optional[Iterable[Union[int, str]]] = None,
    namelist: Optional[str] = DEFAULT_NAMELIST,
    units: Optional[str] = DEFAULT_UNITS,
    postproc_dir: Optional[str] = DEFAULT_POSTPROC_DIR,
    add_exit: bool = True,
) -> str:
    """
    Build a ``jorek2_postproc`` command script from structured parts.

    Parameters
    ----------
    setup : str or list of str, optional
        Commands executed after loading the namelist and before the time loop.
    body : str or list of str, optional
        Commands executed inside every iteration of the ``for step ... do`` loop.
        If no timesteps are given, they are executed once without a loop.
    timesteps : iterable of int/str, optional
        Time steps used to build the ``for`` loop.
    namelist : str, optional
        Namelist file name passed to the ``namelist`` command. Pass ``None`` to
        skip loading a namelist.
    units : str, optional
        Unit system: ``'jorek'``, ``'si'`` or ``'none'``.
    postproc_dir : str, optional
        Output directory passed to ``set_postproc_dir``. Pass ``None`` to keep
        the postproc default (``./postproc/``).
    add_exit : bool
        Append an ``exit`` command at the end of the script.
    """
    lines = []

    if namelist:
        lines.append("namelist {}".format(namelist))

    units_line = _unit_command(units)
    if units_line:
        lines.append(units_line)

    if postproc_dir:
        lines.append("set_postproc_dir {}".format(postproc_dir))

    lines.extend(_flatten_command_lines(setup))

    body_lines = _flatten_command_lines(body)
    step_list = list(timesteps) if timesteps is not None else []
    if step_list and body_lines:
        lines.append(build_for_loop_header(step_list))
        lines.extend("  " + line for line in body_lines)
        lines.append("done")
    elif body_lines:
        lines.extend(body_lines)

    if add_exit:
        lines.append("exit")

    return "\n".join(lines) + "\n"


def default_boundary_expressions(
    data_name: str,
    use_arc_length: bool = True,
) -> List[str]:
    """
    Build the default expression list needed by the Python plotting pipeline.

    When ``use_arc_length`` is true (the default) the 2D unfolded plots use the
    arc length computed from R/Z, so the ``theta`` column is not requested.
    Pass ``use_arc_length=False`` to include ``theta`` for the theta-axis mode.
    """
    expressions = ["R", "Z", "phi"]
    if not use_arc_length:
        expressions.append("theta")
    expressions.append("Psi_N")
    if data_name and data_name not in expressions:
        expressions.append(data_name)
    return expressions


def build_boundary_quantities_script(
    expressions: Sequence[str],
    timesteps: Iterable[Union[int, str]],
    nsub_bnd: Optional[int] = None,
    boundary_args: Optional[Union[str, Sequence[Any]]] = None,
    namelist: Optional[str] = DEFAULT_NAMELIST,
    units: Optional[str] = DEFAULT_UNITS,
    postproc_dir: Optional[str] = DEFAULT_POSTPROC_DIR,
) -> str:
    """Build a postproc script that runs ``boundary_quantities`` for timesteps."""
    if not expressions:
        raise ValueError("expressions 不能为空")

    setup = []
    if nsub_bnd is not None:
        setup.append("set nsub_bnd {}".format(int(nsub_bnd)))

    if boundary_args is None:
        args_suffix = ""
    elif isinstance(boundary_args, str):
        text = boundary_args.strip()
        args_suffix = " " + text if text else ""
    elif isinstance(boundary_args, (list, tuple)):
        parts = [str(item).strip() for item in boundary_args if str(item).strip()]
        args_suffix = " " + " ".join(parts) if parts else ""
    else:
        raise ValueError("boundary_args 必须是字符串或字符串数组")

    body = [
        "expressions " + " ".join(str(name) for name in expressions),
        "boundary_quantities" + args_suffix,
    ]

    return build_command_script(
        setup=setup,
        body=body,
        timesteps=list(timesteps),
        namelist=namelist,
        units=units,
        postproc_dir=postproc_dir,
    )


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(str(path), os.X_OK)


def find_postproc_binary(
    binary: Optional[Union[str, Path]] = None,
    base_dir: Optional[Union[str, Path]] = None,
    run_dir: Optional[Union[str, Path]] = None,
) -> str:
    """
    Locate the compiled ``jorek2_postproc`` executable.

    Resolution order:
    1. explicit ``binary`` path (relative to ``base_dir`` when not absolute);
    2. ``JOREK2_POSTPROC`` environment variable;
    3. ``jorek2_postproc`` on ``PATH``;
    4. ``run_dir/jorek2_postproc`` and common build locations under
       ``~/JOREK_code``.
    """
    if binary:
        candidate = resolve_path(binary, base_dir)
        if _is_executable(candidate):
            return str(candidate)
        raise PostprocError(
            "配置的 jorek2_postproc 可执行文件不存在或不可执行: {}".format(candidate)
        )

    env_binary = os.environ.get("JOREK2_POSTPROC")
    if env_binary:
        candidate = resolve_path(env_binary, base_dir)
        if _is_executable(candidate):
            return str(candidate)
        raise PostprocError(
            "环境变量 JOREK2_POSTPROC 指向的可执行文件不可用: {}".format(candidate)
        )

    which = shutil.which("jorek2_postproc")
    if which:
        return which

    candidates: List[Path] = []
    if run_dir:
        candidates.append(Path(run_dir) / "jorek2_postproc")

    jorek_root = Path.home() / "JOREK_code"
    if jorek_root.is_dir():
        candidates.extend(sorted(jorek_root.glob("*/jorek2_postproc")))
        candidates.extend(sorted(jorek_root.glob("*/*/jorek2_postproc")))

    for candidate in candidates:
        if _is_executable(candidate):
            return str(candidate)

    raise PostprocError(
        "找不到 jorek2_postproc 可执行文件。请先在 JOREK 仓库中执行 "
        "`make jorek2_postproc` 编译，或通过配置项 [jorek2_postproc].binary "
        "（或环境变量 JOREK2_POSTPROC）指定其路径。已搜索: "
        "JOREK2_POSTPROC、PATH、~/JOREK_code/*/jorek2_postproc"
    )


def run_command_script(
    script_text: str,
    run_dir: Union[str, Path],
    binary: Optional[Union[str, Path]] = None,
    launcher: Optional[Union[str, Sequence[str]]] = None,
    timeout: Optional[float] = None,
    log_path: Optional[Union[str, Path]] = None,
    script_path: Optional[Union[str, Path]] = None,
    emit_only: bool = False,
    extra_env: Optional[Dict[str, str]] = None,
) -> PostprocResult:
    """
    Save and/or run a ``jorek2_postproc`` command script.

    The Fortran program is started with ``run_dir`` as working directory and the
    script text piped to stdin.  When ``emit_only`` is true only the script file
    is written and no executable is required.
    """
    saved_script: Optional[str] = None
    if script_path is not None:
        script_target = Path(script_path)
        script_target.parent.mkdir(parents=True, exist_ok=True)
        script_target.write_text(script_text, encoding="utf-8")
        saved_script = str(script_target)

    if emit_only:
        return PostprocResult(returncode=None, script_path=saved_script, emitted_only=True)

    if not binary:
        raise PostprocError("未提供 jorek2_postproc 可执行文件路径")

    work_dir = Path(os.path.expanduser(str(run_dir))).resolve()
    if not work_dir.is_dir():
        raise PostprocError("JOREK 运行目录不存在: {}".format(work_dir))

    binary_path = resolve_path(binary)
    if launcher:
        if isinstance(launcher, str):
            command = shlex.split(launcher)
        else:
            command = [str(part) for part in launcher]
    else:
        command = []
    command.append(str(binary_path))

    env = None
    if extra_env:
        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in extra_env.items()})

    saved_log: Optional[str] = None
    try:
        proc = subprocess.run(
            command,
            cwd=str(work_dir),
            input=script_text,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except FileNotFoundError as exc:
        raise PostprocError("无法启动 jorek2_postproc ({}): {}".format(binary_path, exc)) from exc
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        if log_path is not None and partial:
            log_target = Path(log_path)
            log_target.parent.mkdir(parents=True, exist_ok=True)
            log_target.write_text(partial, encoding="utf-8")
            saved_log = str(log_target)
        raise PostprocError(
            "jorek2_postproc 执行超时 ({} 秒); 日志: {}".format(timeout, saved_log)
        ) from exc

    combined_output = proc.stdout or ""
    if proc.stderr:
        if combined_output and not combined_output.endswith("\n"):
            combined_output += "\n"
        combined_output += proc.stderr

    if log_path is not None:
        log_target = Path(log_path)
        log_target.parent.mkdir(parents=True, exist_ok=True)
        log_target.write_text(combined_output, encoding="utf-8")
        saved_log = str(log_target)

    if proc.returncode != 0:
        tail = "\n".join(combined_output.splitlines()[-40:])
        raise PostprocError(
            "jorek2_postproc 执行失败 (返回码 {})。日志: {}\n{}".format(
                proc.returncode, saved_log, tail
            )
        )

    return PostprocResult(
        returncode=proc.returncode,
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
        script_path=saved_script,
        log_path=saved_log,
        command=command,
    )


def merge_boundary_quantity_files(
    paths: Sequence[Union[str, Path]],
    output_path: Union[str, Path],
) -> str:
    """
    Merge ``boundary_quantities*.dat`` files produced for disjoint timesteps.

    The first file is copied completely; for the remaining files the repeated
    column header lines before the first ``# time step`` block are skipped (same
    idea as the awk merge used in JOREK's ``util/auto_spi_diagnostics.sh``).
    """
    existing = [Path(item) for item in paths if Path(item).is_file()]
    if not existing:
        raise PostprocError("没有可合并的 boundary_quantities 数据文件")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as dst:
        for index, source in enumerate(existing):
            allow_all = index == 0
            with open(source, "r", encoding="utf-8") as src:
                for line in src:
                    if not allow_all:
                        if not line.startswith("# time step"):
                            continue
                        allow_all = True
                    dst.write(line)
    return str(target)


def find_boundary_output(
    postproc_dir: Union[str, Path],
    timesteps: Optional[Iterable[Union[int, str]]] = None,
    since: Optional[float] = None,
) -> Optional[str]:
    """
    Find the newest ``boundary_quantities*.dat`` file produced by postproc.

    If ``since`` is given (a ``time.time()`` timestamp taken before the run),
    only files newer than ``since - 1`` seconds are considered when possible.
    Files whose names contain the requested timesteps are preferred.
    """
    directory = Path(postproc_dir)
    if not directory.is_dir():
        return None

    candidates = [item for item in directory.glob("boundary_quantities*.dat") if item.is_file()]
    if not candidates:
        return None

    if since is not None:
        recent = [item for item in candidates if item.stat().st_mtime >= since - 1.0]
        if recent:
            candidates = recent

    step_strings: List[str] = []
    if timesteps is not None:
        for step in normalize_steps(timesteps):
            step_strings.extend(["{:06d}".format(step), "{:05d}".format(step), str(step)])

    def sort_key(item: Path) -> Any:
        name = item.name
        matches = sum(1 for token in step_strings if token in name)
        return (matches, item.stat().st_mtime)

    candidates.sort(key=sort_key, reverse=True)
    return str(candidates[0])
