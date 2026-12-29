"""
Declarative workflow runner for ``jorek_postproc``.

A TOML file placed in the working directory describes one or more tasks
(``plot_set``, ``standard``, ``energy_impact`` or ``jorek2_postproc``) together
with their parameters.  Running::

    python -m jorek_postproc run workflow.toml

loads the TOML file, resolves paths relative to the configuration file and
executes the tasks in order.  Plot tasks can optionally ask the Fortran
``jorek2_postproc`` program to generate the boundary quantities data first by
setting ``use_jorek2_postproc = true``.
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:  # pragma: no cover
        tomllib = None  # type: ignore

from .config import ProcessingConfig
from .jorek_runner import (
    DEFAULT_BASE_EXPRESSIONS,
    DEFAULT_NAMELIST,
    DEFAULT_POSTPROC_DIR,
    DEFAULT_UNITS,
    build_boundary_quantities_script,
    build_command_script,
    find_boundary_output,
    find_postproc_binary,
    resolve_path,
    run_command_script,
)


TASK_TYPES = ("plot_set", "standard", "energy_impact", "jorek2_postproc")

TOP_LEVEL_KEYS = {"project", "defaults", "jorek2_postproc", "tasks"}
PROJECT_KEYS = {"device", "output_dir"}

POSTPROC_OPTION_KEYS = {
    "binary",
    "run_dir",
    "namelist",
    "units",
    "postproc_dir",
    "expressions",
    "boundary_args",
    "nsub_bnd",
    "launcher",
    "timeout",
}

COMMON_TASK_KEYS = {
    "name",
    "type",
    "enabled",
    "timesteps",
    "data_name",
    "device",
    "output_dir",
    "debug",
}

PLOT_TASK_KEYS = COMMON_TASK_KEYS | {
    "boundary_file",
    "use_jorek2_postproc",
    "postproc",
    "dim",
    "limits",
    "data_limits",
    "norm_factor",
    "plot_surface",
    "plot_scatter",
    "plot_overall",
    "overall",
    "log_norm",
    "find_max",
    "plot_max_slice",
    "xpoints",
    "save_convolution",
    "show_left_plot",
    "show_right_plot",
    "left_only",
    "right_only",
    "use_arc_length",
    "use_jorek_h5",
    "iplane",
    "plane",
    "field",
    "dpi",
}

POSTPROC_TASK_KEYS = COMMON_TASK_KEYS | {
    "run_dir",
    "binary",
    "namelist",
    "units",
    "postproc_dir",
    "setup",
    "body",
    "script",
    "launcher",
    "timeout",
}

DEFAULTABLE_KEYS = PLOT_TASK_KEYS - {
    "name",
    "type",
    "enabled",
    "timesteps",
    "boundary_file",
    "output_dir",
    "use_jorek2_postproc",
    "postproc",
}

DEFAULT_DATA_NAME = "heatF_tot_cd"
DEFAULT_NORM_FACTOR = 4.1006e-07


class WorkflowConfigError(ValueError):
    """Raised when a workflow TOML file is invalid."""


@dataclass
class WorkflowConfig:
    """Parsed workflow configuration."""

    path: Path
    base_dir: Path
    project: Dict[str, Any]
    defaults: Dict[str, Any]
    postproc: Dict[str, Any]
    tasks: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# TOML loading and validation
# ---------------------------------------------------------------------------

def _check_mapping(value: Any, where: str, allowed_keys: Sequence[str]) -> None:
    if not isinstance(value, dict):
        raise WorkflowConfigError("{} 必须是 TOML table".format(where))
    unknown = sorted(set(value) - set(allowed_keys))
    if unknown:
        raise WorkflowConfigError(
            "{} 包含未知配置项 {}；可用项: {}".format(
                where, unknown, sorted(allowed_keys)
            )
        )


def _read_toml(path: Path) -> Dict[str, Any]:
    if tomllib is None:
        raise WorkflowConfigError(
            "读取 TOML 配置需要 Python 3.11+ 或安装 tomli (pip install tomli)"
        )
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise WorkflowConfigError("TOML 语法错误 ({}): {}".format(path, exc)) from exc
    except OSError as exc:
        raise WorkflowConfigError("无法读取配置文件 {}: {}".format(path, exc)) from exc


def _parse_timestep_value(value: Any) -> List[int]:
    if isinstance(value, bool):
        raise WorkflowConfigError("timesteps 不能是布尔值")
    if isinstance(value, int):
        if value < 0:
            raise WorkflowConfigError("timesteps 不能为负数: {}".format(value))
        return [value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise WorkflowConfigError("timesteps 不能为空字符串")
        if "," in text or " " in text:
            steps: List[int] = []
            for part in text.replace(",", " ").split():
                steps.extend(_parse_timestep_value(part))
            return steps
        if ":" in text:
            parts = text.split(":")
            if len(parts) not in (2, 3):
                raise WorkflowConfigError("无法解析 timesteps 范围: {!r}".format(value))
            try:
                start = int(parts[0])
                stop = int(parts[1])
                step = int(parts[2]) if len(parts) == 3 else 1
            except ValueError as exc:
                raise WorkflowConfigError("无法解析 timesteps 范围: {!r}".format(value)) from exc
            if step <= 0:
                raise WorkflowConfigError("timesteps 范围步长必须为正: {!r}".format(value))
            if stop < start:
                raise WorkflowConfigError("timesteps 范围终点小于起点: {!r}".format(value))
            if start < 0:
                raise WorkflowConfigError("timesteps 不能为负数: {!r}".format(value))
            return list(range(start, stop + 1, step))
        try:
            number = int(text)
        except ValueError as exc:
            raise WorkflowConfigError("无法解析 timesteps: {!r}".format(value)) from exc
        if number < 0:
            raise WorkflowConfigError("timesteps 不能为负数: {!r}".format(value))
        return [number]
    if isinstance(value, (list, tuple)):
        steps = []
        for item in value:
            steps.extend(_parse_timestep_value(item))
        return steps
    raise WorkflowConfigError(
        "timesteps 类型不支持: {}；应为整数、字符串或它们的数组".format(
            type(value).__name__
        )
    )


def normalize_timesteps(value: Any) -> List[str]:
    """Normalize ``timesteps`` into zero-padded 6-digit strings."""
    steps = _parse_timestep_value(value)
    result: List[str] = []
    for step in steps:
        token = "{:06d}".format(step)
        if token not in result:
            result.append(token)
    return result


def load_workflow(config_path: Any) -> WorkflowConfig:
    """Load and validate a TOML workflow configuration file."""
    path = Path(os.path.expanduser(str(config_path)))
    if path.is_dir():
        path = path / "workflow.toml"
    if not path.is_file():
        raise FileNotFoundError("找不到工作流配置文件: {}".format(path))
    path = path.resolve()

    data = _read_toml(path)
    if not isinstance(data, dict):
        raise WorkflowConfigError("工作流配置文件顶层必须是 TOML table")
    _check_mapping(data, "顶层配置", TOP_LEVEL_KEYS)

    project = data.get("project", {})
    _check_mapping(project, "[project]", PROJECT_KEYS)

    defaults = data.get("defaults", {})
    _check_mapping(defaults, "[defaults]", DEFAULTABLE_KEYS)

    postproc = data.get("jorek2_postproc", {})
    _check_mapping(postproc, "[jorek2_postproc]", POSTPROC_OPTION_KEYS)

    tasks_raw = data.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise WorkflowConfigError("配置中至少需要一个 [[tasks]] 任务")

    tasks: List[Dict[str, Any]] = []
    seen_names = set()
    for index, raw_task in enumerate(tasks_raw):
        if not isinstance(raw_task, dict):
            raise WorkflowConfigError("tasks[{}] 必须是 TOML table ([[tasks]])".format(index))

        name = raw_task.get("name")
        if not isinstance(name, str) or not name.strip():
            raise WorkflowConfigError("tasks[{}] 缺少字符串类型的 name".format(index))
        if name in seen_names:
            raise WorkflowConfigError("任务名称重复: {}".format(name))
        seen_names.add(name)

        task_type = raw_task.get("type")
        if task_type not in TASK_TYPES:
            raise WorkflowConfigError(
                "任务 '{}' 的 type 无效: {!r}；可选: {}".format(
                    name, task_type, ", ".join(TASK_TYPES)
                )
            )

        allowed = POSTPROC_TASK_KEYS if task_type == "jorek2_postproc" else PLOT_TASK_KEYS
        _check_mapping(raw_task, "任务 '{}'".format(name), allowed)

        if "enabled" in raw_task and not isinstance(raw_task["enabled"], bool):
            raise WorkflowConfigError(
                "任务 '{}' 的 enabled 必须是布尔值 (true/false)".format(name)
            )

        if "postproc" in raw_task:
            _check_mapping(
                raw_task["postproc"],
                "任务 '{}'.postproc".format(name),
                POSTPROC_OPTION_KEYS,
            )

        if task_type == "jorek2_postproc":
            if not any(key in raw_task for key in ("script", "setup", "body")):
                raise WorkflowConfigError(
                    "任务 '{}' (jorek2_postproc) 至少需要提供 script、setup 或 body 之一".format(name)
                )
            if "body" in raw_task and "script" not in raw_task and "timesteps" not in raw_task:
                raise WorkflowConfigError(
                    "任务 '{}' 定义了 body 循环体命令，必须同时提供 timesteps".format(name)
                )
        else:
            if "timesteps" not in raw_task:
                raise WorkflowConfigError("任务 '{}' 缺少 timesteps".format(name))
            if "boundary_file" not in raw_task and not raw_task.get("use_jorek2_postproc"):
                raise WorkflowConfigError(
                    "任务 '{}' 需要 boundary_file，或将 use_jorek2_postproc 设为 true "
                    "由 jorek2_postproc 生成数据".format(name)
                )

        if "timesteps" in raw_task:
            normalize_timesteps(raw_task["timesteps"])

        tasks.append(dict(raw_task))

    return WorkflowConfig(
        path=path,
        base_dir=path.parent,
        project=dict(project),
        defaults=dict(defaults),
        postproc=dict(postproc),
        tasks=tasks,
    )


# ---------------------------------------------------------------------------
# Task preparation helpers
# ---------------------------------------------------------------------------

def _merged_task(wf: WorkflowConfig, task: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(wf.defaults)
    merged.update(task)
    return merged


def _task_output_dir(wf: WorkflowConfig, task: Dict[str, Any]) -> Path:
    raw = task.get("output_dir")
    if raw is not None:
        return resolve_path(raw, wf.base_dir)
    project_output = wf.project.get("output_dir", "workflow_output")
    return resolve_path(project_output, wf.base_dir) / task["name"]


def _build_postproc_settings(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    include_top_level: bool = False,
) -> Dict[str, Any]:
    settings = dict(wf.postproc)
    if include_top_level:
        for key in (
            "binary",
            "run_dir",
            "namelist",
            "units",
            "postproc_dir",
            "launcher",
            "timeout",
        ):
            if key in task:
                settings[key] = task[key]
    extra = task.get("postproc")
    if isinstance(extra, dict):
        settings.update(extra)
    return settings


def _parse_timeout(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise WorkflowConfigError("timeout 必须是数字（秒）: {!r}".format(value)) from exc
    if timeout <= 0:
        raise WorkflowConfigError("timeout 必须大于 0: {!r}".format(value))
    return timeout


def _require_run_dir(wf: WorkflowConfig, settings: Dict[str, Any], task_name: str) -> Path:
    raw = settings.get("run_dir")
    if not raw:
        raise WorkflowConfigError(
            "任务 '{}' 需要 run_dir（在 [jorek2_postproc] 或任务配置中设置）".format(task_name)
        )
    return resolve_path(raw, wf.base_dir)


def _flatten_command_lines(value: Any, field_name: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [line.strip() for line in value.splitlines() if line.strip()]
    if isinstance(value, (list, tuple)):
        lines: List[str] = []
        for item in value:
            if isinstance(item, str):
                lines.extend(line.strip() for line in item.splitlines() if line.strip())
            else:
                lines.append(str(item))
        return lines
    raise WorkflowConfigError(
        "{} 必须是字符串或字符串数组".format(field_name)
    )


def _boundary_expressions(settings: Dict[str, Any], data_name: str) -> List[str]:
    raw = settings.get("expressions")
    if raw is None:
        expressions = list(DEFAULT_BASE_EXPRESSIONS)
    elif isinstance(raw, str):
        expressions = raw.split()
    elif isinstance(raw, (list, tuple)):
        expressions = [str(item).strip() for item in raw if str(item).strip()]
    else:
        raise WorkflowConfigError("expressions 必须是字符串或字符串数组")
    if data_name and data_name not in expressions:
        expressions.append(data_name)
    return expressions


def _build_boundary_postproc_script(
    task: Dict[str, Any],
    settings: Dict[str, Any],
    timesteps: Sequence[str],
) -> str:
    data_name = str(task.get("data_name", DEFAULT_DATA_NAME))
    expressions = _boundary_expressions(settings, data_name)
    return build_boundary_quantities_script(
        expressions=expressions,
        timesteps=timesteps,
        nsub_bnd=settings.get("nsub_bnd"),
        boundary_args=settings.get("boundary_args"),
        namelist=settings.get("namelist", DEFAULT_NAMELIST),
        units=settings.get("units", DEFAULT_UNITS),
        postproc_dir=settings.get("postproc_dir", DEFAULT_POSTPROC_DIR),
    )


def _build_standalone_postproc_script(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    settings: Dict[str, Any],
) -> str:
    raw_script = task.get("script")
    if raw_script is not None:
        if isinstance(raw_script, (list, tuple)):
            script_text = "\n".join(str(line) for line in raw_script)
        else:
            script_text = str(raw_script)
        if not script_text.endswith("\n"):
            script_text += "\n"
        return script_text

    setup = _flatten_command_lines(task.get("setup"), "setup")
    body = _flatten_command_lines(task.get("body"), "body")
    timesteps = task.get("timesteps")
    return build_command_script(
        setup=setup,
        body=body,
        timesteps=timesteps,
        namelist=settings.get("namelist", DEFAULT_NAMELIST),
        units=settings.get("units", DEFAULT_UNITS),
        postproc_dir=settings.get("postproc_dir", DEFAULT_POSTPROC_DIR),
    )


def _resolve_xpoints(task: Dict[str, Any], device: str, debug: bool) -> Any:
    raw = task.get("xpoints")
    if raw is not None:
        try:
            array = np.asarray(raw, dtype=float)
        except (TypeError, ValueError) as exc:
            raise WorkflowConfigError("xpoints 必须是 4 个数字或两个 [x, z] 点") from exc
        if array.size != 4:
            raise WorkflowConfigError(
                "xpoints 需要 4 个数字 [x1, z1, x2, z2]，当前数量: {}".format(array.size)
            )
        return array.reshape(-1).tolist()

    try:
        from .geometry import get_device_geometry

        device_geometry = get_device_geometry(device, None, None, debug=debug)
        return device_geometry.xpoints
    except Exception:
        return []


def _find_h5_file(
    wf: WorkflowConfig,
    time_value: str,
    settings: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    text = str(time_value).strip()
    try:
        filename = "jorek{:06d}.h5".format(int(text))
    except ValueError:
        filename = text if text.endswith(".h5") else "jorek{}.h5".format(text)

    search_dirs: List[Path] = []
    run_dir_raw = settings.get("run_dir") if settings else None
    if not run_dir_raw:
        run_dir_raw = wf.postproc.get("run_dir")
    if run_dir_raw:
        search_dirs.append(resolve_path(run_dir_raw, wf.base_dir))
    search_dirs.append(wf.base_dir)

    for directory in search_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return str(candidate)
    return None


def _resolve_h5_options(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    settings: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], Optional[str], int, str]:
    raw = task.get("use_jorek_h5")
    iplane = int(task.get("iplane", task.get("plane", 1)))
    field = str(task.get("field", "psi"))

    if raw is None:
        return None, None, iplane, field

    if isinstance(raw, bool):
        raise WorkflowConfigError("use_jorek_h5 不能是布尔值")

    if isinstance(raw, (int, str)):
        time_value = str(raw)
        return time_value, _find_h5_file(wf, time_value, settings), iplane, field

    if isinstance(raw, dict):
        _check_mapping(raw, "use_jorek_h5", {"time", "file", "plane", "iplane", "field"})
        if "plane" in raw:
            iplane = int(raw["plane"])
        if "iplane" in raw:
            iplane = int(raw["iplane"])
        if "field" in raw:
            field = str(raw["field"])
        if "file" in raw:
            time_value = str(raw["time"]) if "time" in raw else None
            return time_value, str(resolve_path(raw["file"], wf.base_dir)), iplane, field
        if "time" in raw:
            time_value = str(raw["time"])
            return time_value, _find_h5_file(wf, time_value, settings), iplane, field
        raise WorkflowConfigError("use_jorek_h5 表必须包含 time 或 file")

    raise WorkflowConfigError("use_jorek_h5 应为时间标签、时间/文件表或省略")


def build_processing_config(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    boundary_file: Path,
    output_dir: Path,
) -> ProcessingConfig:
    """Convert a workflow task dictionary into a ``ProcessingConfig``."""
    task_type = task["type"]
    timesteps = normalize_timesteps(task["timesteps"])
    data_name = str(task.get("data_name", DEFAULT_DATA_NAME))
    device = str(task.get("device", wf.project.get("device", "EXL50U")))
    debug = bool(task.get("debug", False))

    dim = task.get("dim")
    if dim is None:
        dim = "2d" if task_type in ("plot_set", "energy_impact") else "3d"
    if dim not in ("2d", "3d"):
        raise WorkflowConfigError(
            "任务 '{}' 的 dim 必须是 '2d' 或 '3d'，当前: {!r}".format(task["name"], dim)
        )

    plot_surface = bool(task.get("plot_surface", True))
    if task.get("plot_scatter", False):
        if task.get("plot_surface", False):
            raise WorkflowConfigError(
                "任务 '{}' 中 plot_surface 与 plot_scatter 不能同时为 true".format(task["name"])
            )
        plot_surface = False

    limits_raw = task.get("limits", task.get("data_limits"))
    limits: Optional[List[float]] = None
    if limits_raw is not None:
        if not isinstance(limits_raw, (list, tuple)) or len(limits_raw) != 2:
            raise WorkflowConfigError(
                "任务 '{}' 的 limits 必须是 [min, max] 两个数字".format(task["name"])
            )
        limits = [float(limits_raw[0]), float(limits_raw[1])]

    norm_factor = task.get("norm_factor", DEFAULT_NORM_FACTOR)
    if norm_factor is not None:
        norm_factor = float(norm_factor)

    xpoints = _resolve_xpoints(task, device, debug)

    show_left = bool(task.get("show_left_plot", True))
    show_right = bool(task.get("show_right_plot", True))
    if task.get("left_only", False):
        show_right = False
    if task.get("right_only", False):
        show_left = False

    postproc_settings = _build_postproc_settings(wf, task)
    use_jorek_h5, jorek_h5_path, iplane, field = _resolve_h5_options(
        wf, task, postproc_settings
    )

    return ProcessingConfig(
        file_path=str(boundary_file),
        timesteps=timesteps,
        data_name=data_name,
        device=device,
        data_limits=limits,
        norm_factor=norm_factor,
        plot_surface=plot_surface,
        plot_overall=bool(task.get("overall", task.get("plot_overall", False))),
        log_norm=bool(task.get("log_norm", False)),
        find_max=bool(task.get("find_max", False)),
        plot_max_slice=bool(task.get("plot_max_slice", False)),
        output_dir=str(output_dir),
        xpoints=xpoints,
        debug=debug,
        energy_impact=(task_type == "energy_impact"),
        save_convolution=bool(task.get("save_convolution", False)),
        mode=task_type,
        dim=dim,
        show_left_plot=show_left,
        show_right_plot=show_right,
        use_arc_length=bool(task.get("use_arc_length", False)),
        use_jorek_h5=use_jorek_h5,
        iplane=iplane,
        field=field,
        dpi=int(task.get("dpi", 300)),
        jorek_h5_path=jorek_h5_path,
    )


def _format_conf_summary(conf: ProcessingConfig) -> str:
    lines = [
        "  模式 (mode): {}".format(conf.mode),
        "  边界量文件: {}".format(conf.file_path),
        "  时间步: {}".format(", ".join(conf.timesteps)),
        "  物理量: {}".format(conf.data_name),
        "  设备: {}".format(conf.device),
        "  维度: {}".format(conf.dim),
        "  输出目录: {}".format(conf.output_dir),
        "  log_norm={}, find_max={}, plot_surface={}, plot_overall={}".format(
            conf.log_norm, conf.find_max, conf.plot_surface, conf.plot_overall
        ),
    ]
    if conf.use_jorek_h5 is not None or conf.jorek_h5_path is not None:
        lines.append(
            "  JOREK HDF5 叠加: time={}, plane={}, field={}, path={}".format(
                conf.use_jorek_h5, conf.iplane, conf.field, conf.jorek_h5_path
            )
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Task execution
# ---------------------------------------------------------------------------

def _run_postproc_task(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    dry_run: bool,
    emit_only: bool,
) -> str:
    settings = _build_postproc_settings(wf, task, include_top_level=True)
    script_text = _build_standalone_postproc_script(wf, task, settings)
    out_dir = _task_output_dir(wf, task)
    script_path = out_dir / "postproc_{}.txt".format(task["name"])
    log_path = out_dir / "postproc_{}.log".format(task["name"])

    if dry_run:
        print("[dry-run] jorek2_postproc 命令脚本:")
        print(script_text.rstrip())
        return "dry-run"

    if emit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script_text, encoding="utf-8")
        print("已生成 postproc 命令脚本: {}".format(script_path))
        return "脚本已生成: {}".format(script_path)

    run_dir = _require_run_dir(wf, settings, task["name"])
    binary = find_postproc_binary(
        settings.get("binary"), base_dir=wf.base_dir, run_dir=run_dir
    )
    print("运行 jorek2_postproc: {}".format(binary))
    print("工作目录: {}".format(run_dir))
    result = run_command_script(
        script_text,
        run_dir=run_dir,
        binary=binary,
        launcher=settings.get("launcher"),
        timeout=_parse_timeout(settings.get("timeout")),
        log_path=log_path,
        script_path=script_path,
    )
    print("  命令脚本: {}".format(result.script_path))
    print("  运行日志: {}".format(result.log_path))
    return "postproc 完成 (输出目录: {})".format(
        settings.get("postproc_dir", DEFAULT_POSTPROC_DIR)
    )


def _run_boundary_postproc(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    settings: Dict[str, Any],
    timesteps: Sequence[str],
    out_dir: Path,
) -> Path:
    run_dir = _require_run_dir(wf, settings, task["name"])
    script_text = _build_boundary_postproc_script(task, settings, timesteps)
    script_path = out_dir / "postproc_{}.txt".format(task["name"])
    log_path = out_dir / "postproc_{}.log".format(task["name"])

    binary = find_postproc_binary(
        settings.get("binary"), base_dir=wf.base_dir, run_dir=run_dir
    )
    print("运行 jorek2_postproc 生成边界量数据: {}".format(binary))
    print("工作目录: {}".format(run_dir))
    started = time.time()
    result = run_command_script(
        script_text,
        run_dir=run_dir,
        binary=binary,
        launcher=settings.get("launcher"),
        timeout=_parse_timeout(settings.get("timeout")),
        log_path=log_path,
        script_path=script_path,
    )
    print("  命令脚本: {}".format(result.script_path))
    print("  运行日志: {}".format(result.log_path))

    postproc_dir_raw = settings.get("postproc_dir", DEFAULT_POSTPROC_DIR)
    postproc_dir = Path(os.path.expanduser(str(postproc_dir_raw)))
    if not postproc_dir.is_absolute():
        postproc_dir = run_dir / postproc_dir

    boundary_cfg = task.get("boundary_file")
    if boundary_cfg:
        candidates = [
            resolve_path(boundary_cfg, wf.base_dir),
            resolve_path(boundary_cfg, run_dir),
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            "postproc 已运行，但配置的 boundary_file 不存在；已检查: {}".format(
                ", ".join(str(item) for item in candidates)
            )
        )

    found = find_boundary_output(postproc_dir, timesteps, since=started)
    if not found:
        raise FileNotFoundError(
            "postproc 已运行，但未在 {} 找到 boundary_quantities*.dat；"
            "请检查 postproc 日志 {}".format(postproc_dir, log_path)
        )
    print("  自动定位边界量数据: {}".format(found))
    return Path(found)


def _execute_plot_task(conf: ProcessingConfig, task_type: str) -> None:
    if task_type == "plot_set":
        from . import boundary_analysis

        boundary_analysis.run_boundary_analysis(conf)
    elif task_type == "standard":
        from .cli import process_single_timestep

        process_single_timestep(conf)
    elif task_type == "energy_impact":
        from . import energy_impact

        energy_impact.run_energy_impact_analysis(conf)
    else:  # pragma: no cover - validated earlier
        raise WorkflowConfigError("未知任务类型: {}".format(task_type))


def _run_plot_task(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    dry_run: bool,
    emit_only: bool,
) -> str:
    merged = _merged_task(wf, task)
    timesteps = normalize_timesteps(merged["timesteps"])
    out_dir = _task_output_dir(wf, merged)
    settings = _build_postproc_settings(wf, merged)

    use_postproc = bool(merged.get("use_jorek2_postproc", False))

    if emit_only:
        if not use_postproc:
            return "emit-only 模式已跳过（非 postproc 任务）"
        script_text = _build_boundary_postproc_script(merged, settings, timesteps)
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path = out_dir / "postproc_{}.txt".format(task["name"])
        script_path.write_text(script_text, encoding="utf-8")
        print("已生成 postproc 命令脚本: {}".format(script_path))
        return "脚本已生成: {}".format(script_path)

    boundary_file: Optional[Path] = None
    if use_postproc:
        script_text = _build_boundary_postproc_script(merged, settings, timesteps)
        if dry_run:
            print("[dry-run] 将先运行 jorek2_postproc 生成边界量数据:")
            print(script_text.rstrip())
            raw_bf = merged.get("boundary_file")
            placeholder = resolve_path(raw_bf, wf.base_dir) if raw_bf else Path("<自动定位>")
            boundary_file = placeholder
        else:
            boundary_file = _run_boundary_postproc(wf, merged, settings, timesteps, out_dir)
    else:
        raw_bf = merged.get("boundary_file")
        if not raw_bf:
            raise WorkflowConfigError("任务 '{}' 缺少 boundary_file".format(task["name"]))
        boundary_file = resolve_path(raw_bf, wf.base_dir)

    conf = build_processing_config(wf, merged, boundary_file, out_dir)

    if dry_run:
        print("[dry-run] 绘图任务参数:")
        print(_format_conf_summary(conf))
        return "dry-run"

    if boundary_file is None or not boundary_file.is_file():
        raise FileNotFoundError("边界量数据文件不存在: {}".format(boundary_file))

    _execute_plot_task(conf, task["type"])
    return "输出目录: {}".format(conf.output_dir)


def _run_task(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    dry_run: bool,
    emit_only: bool,
) -> str:
    if task["type"] == "jorek2_postproc":
        return _run_postproc_task(wf, task, dry_run=dry_run, emit_only=emit_only)
    return _run_plot_task(wf, task, dry_run=dry_run, emit_only=emit_only)


def run_workflow(
    wf: WorkflowConfig,
    only: Optional[Sequence[str]] = None,
    dry_run: bool = False,
    emit_only: bool = False,
) -> int:
    """Execute the workflow tasks and return a process exit code."""
    tasks = list(wf.tasks)
    if only:
        wanted = set(only)
        known = {task["name"] for task in tasks}
        missing = sorted(wanted - known)
        if missing:
            raise WorkflowConfigError(
                "--only 指定了不存在的任务: {}；可用任务: {}".format(
                    missing, sorted(known)
                )
            )
        tasks = [task for task in tasks if task["name"] in wanted]

    results: List[Tuple[str, str, str]] = []
    for task in tasks:
        print("=" * 70)
        print("任务: {}  (type={})".format(task["name"], task["type"]))
        print("=" * 70)
        if not task.get("enabled", True):
            detail = "enabled = false，已跳过"
            results.append((task["name"], "SKIP", detail))
            print("○ 任务 '{}' 已禁用，跳过".format(task["name"]))
            continue
        try:
            detail = _run_task(wf, task, dry_run=dry_run, emit_only=emit_only)
            results.append((task["name"], "OK", detail))
            print("✓ 任务 '{}' 完成: {}".format(task["name"], detail))
        except Exception as exc:  # noqa: BLE001 - 汇总每个任务的错误
            detail = "{}: {}".format(type(exc).__name__, exc)
            results.append((task["name"], "FAIL", detail))
            print("✗ 任务 '{}' 失败: {}".format(task["name"], detail))

    print("=" * 70)
    print("工作流汇总:")
    for name, status, detail in results:
        print("  [{}] {}: {}".format(status, name, detail))
    print("=" * 70)
    return 0 if all(status != "FAIL" for _, status, _ in results) else 1


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def workflow_cli(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ``python -m jorek_postproc run <config.toml>``."""
    parser = argparse.ArgumentParser(
        prog="jorek-postproc run",
        description="按 TOML 工作流配置执行 JOREK 后处理任务",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "示例:\n"
            "  python -m jorek_postproc run workflow.toml\n"
            "  python -m jorek_postproc run workflow.toml --list\n"
            "  python -m jorek_postproc run workflow.toml --only heatflux_2d\n"
            "  python -m jorek_postproc run workflow.toml --dry-run\n"
            "  python -m jorek_postproc run workflow.toml --emit-only\n"
        ),
    )
    parser.add_argument(
        "config",
        nargs="?",
        default="workflow.toml",
        help="TOML 工作流配置文件路径 (默认: workflow.toml)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        help="只运行指定名称的任务（可指定多个）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印任务参数/postproc 命令脚本，不执行",
    )
    parser.add_argument(
        "--emit-only",
        action="store_true",
        help="只为需要 jorek2_postproc 的任务生成命令脚本文件，不执行任何任务",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出配置中的任务后退出",
    )
    args = parser.parse_args(argv)

    try:
        wf = load_workflow(args.config)
    except Exception as exc:  # noqa: BLE001
        print("✗ 加载配置失败: {}".format(exc), file=sys.stderr)
        return 1

    if args.list:
        print("配置文件: {}".format(wf.path))
        for task in wf.tasks:
            extra = ""
            if "timesteps" in task:
                extra = "  timesteps={}".format(normalize_timesteps(task["timesteps"]))
            if not task.get("enabled", True):
                extra += "  [disabled]"
            print("  - {}  (type={}){}".format(task["name"], task["type"], extra))
        return 0

    try:
        return run_workflow(
            wf,
            only=args.only,
            dry_run=args.dry_run,
            emit_only=args.emit_only,
        )
    except WorkflowConfigError as exc:
        print("✗ 配置错误: {}".format(exc), file=sys.stderr)
        return 1
