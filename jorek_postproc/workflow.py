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
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    DEFAULT_NAMELIST,
    DEFAULT_POSTPROC_DIR,
    DEFAULT_UNITS,
    build_boundary_quantities_script,
    build_command_script,
    default_boundary_expressions,
    find_boundary_output,
    find_postproc_binary,
    merge_boundary_quantity_files,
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
    "omp_num_threads",
}

GLOBAL_POSTPROC_KEYS = POSTPROC_OPTION_KEYS | {"parallel_workers"}

COMMON_TASK_KEYS = {
    "name",
    "type",
    "enabled",
    "timesteps",
    "data_name",
    "data_names",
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


def _validate_data_names_list(value: Any, where: str) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise WorkflowConfigError(
            "{} 必须是非空的字符串数组（或字符串）".format(where)
        )
    names: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise WorkflowConfigError(
                "{} 中的每一项必须是非空字符串: {!r}".format(where, item)
            )
        name = item.strip()
        if name not in names:
            names.append(name)
    return names


def _task_data_names(task: Dict[str, Any]) -> List[str]:
    """Return the data quantity names of a task (supports data_name/data_names)."""
    has_single = "data_name" in task
    has_multi = "data_names" in task
    if has_single and has_multi:
        raise WorkflowConfigError(
            "data_name 与 data_names 不能同时设置，请只保留其中一个"
        )
    if has_multi:
        return _validate_data_names_list(task["data_names"], "data_names")
    if has_single:
        raw = task["data_name"]
        if isinstance(raw, (list, tuple)):
            return _validate_data_names_list(raw, "data_name")
        if not isinstance(raw, str) or not raw.strip():
            raise WorkflowConfigError("data_name 必须是非空字符串或字符串数组")
        return [raw.strip()]
    return [DEFAULT_DATA_NAME]


def _validate_positive_int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise WorkflowConfigError(
            "{} 必须是 >= 1 的整数，当前: {!r}".format(where, value)
        )
    return int(value)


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
    if "data_name" in defaults or "data_names" in defaults:
        _task_data_names(defaults)

    postproc = data.get("jorek2_postproc", {})
    _check_mapping(postproc, "[jorek2_postproc]", GLOBAL_POSTPROC_KEYS)
    if "parallel_workers" in postproc:
        _validate_positive_int(
            postproc["parallel_workers"], "[jorek2_postproc].parallel_workers"
        )
    if "omp_num_threads" in postproc:
        _validate_positive_int(
            postproc["omp_num_threads"], "[jorek2_postproc].omp_num_threads"
        )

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

        if "data_name" in raw_task or "data_names" in raw_task:
            try:
                _task_data_names(raw_task)
            except WorkflowConfigError as exc:
                raise WorkflowConfigError("任务 '{}': {}".format(name, exc)) from exc

        if "postproc" in raw_task:
            _check_mapping(
                raw_task["postproc"],
                "任务 '{}'.postproc".format(name),
                POSTPROC_OPTION_KEYS,
            )
            if "omp_num_threads" in raw_task["postproc"]:
                _validate_positive_int(
                    raw_task["postproc"]["omp_num_threads"],
                    "任务 '{}'.postproc.omp_num_threads".format(name),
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
    # 任务显式指定 data_name/data_names 时，覆盖 defaults 中另一种写法
    if "data_name" in task or "data_names" in task:
        merged.pop("data_name", None)
        merged.pop("data_names", None)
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


def _parallel_workers(wf: WorkflowConfig) -> int:
    return int(wf.postproc.get("parallel_workers", 1))


def _postproc_env(settings: Dict[str, Any]) -> Optional[Dict[str, str]]:
    omp_threads = settings.get("omp_num_threads")
    if omp_threads is None:
        return None
    return {"OMP_NUM_THREADS": str(_validate_positive_int(omp_threads, "omp_num_threads"))}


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


def _boundary_expressions(
    task: Dict[str, Any],
    settings: Dict[str, Any],
    data_names: Any,
) -> List[str]:
    if isinstance(data_names, str):
        names = [data_names]
    else:
        names = [str(name).strip() for name in data_names if str(name).strip()]

    use_arc_length = bool(task.get("use_arc_length", True))
    raw = settings.get("expressions")
    if raw is None:
        expressions = default_boundary_expressions(
            names[0] if names else "", use_arc_length=use_arc_length
        )
    elif isinstance(raw, str):
        expressions = [item for item in raw.split() if item]
    elif isinstance(raw, (list, tuple)):
        expressions = [str(item).strip() for item in raw if str(item).strip()]
    else:
        raise WorkflowConfigError("expressions 必须是字符串或字符串数组")
    if not use_arc_length and "theta" not in expressions:
        expressions.append("theta")
    for name in names:
        if name and name not in expressions:
            expressions.append(name)
    return expressions


def _build_boundary_postproc_script(
    task: Dict[str, Any],
    settings: Dict[str, Any],
    timesteps: Sequence[str],
) -> str:
    data_names = _task_data_names(task)
    expressions = _boundary_expressions(task, settings, data_names)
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
    data_name: Optional[str] = None,
) -> ProcessingConfig:
    """
    Convert a workflow task dictionary into a ``ProcessingConfig``.

    For tasks with multiple ``data_names``, pass ``data_name`` to select the
    quantity for this configuration; otherwise the first name is used.
    """
    task_type = task["type"]
    timesteps = normalize_timesteps(task["timesteps"])
    data_names = _task_data_names(task)
    chosen_name = data_name if data_name is not None else data_names[0]
    if not isinstance(chosen_name, str) or not chosen_name.strip():
        raise WorkflowConfigError("data_name 必须是非空字符串")
    chosen_name = chosen_name.strip()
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
        data_name=chosen_name,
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
        use_arc_length=bool(task.get("use_arc_length", True)),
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

def _run_standalone_postproc(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    settings: Dict[str, Any],
    out_dir: Path,
    quiet: bool = False,
) -> str:
    script_text = _build_standalone_postproc_script(wf, task, settings)
    script_path = out_dir / "postproc_{}.txt".format(task["name"])
    log_path = out_dir / "postproc_{}.log".format(task["name"])

    run_dir = _require_run_dir(wf, settings, task["name"])
    binary = find_postproc_binary(
        settings.get("binary"), base_dir=wf.base_dir, run_dir=run_dir
    )
    if not quiet:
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
        extra_env=_postproc_env(settings),
    )
    if not quiet:
        print("  命令脚本: {}".format(result.script_path))
        print("  运行日志: {}".format(result.log_path))
    return "postproc 完成 (输出目录: {})".format(
        settings.get("postproc_dir", DEFAULT_POSTPROC_DIR)
    )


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

    if dry_run:
        print("[dry-run] jorek2_postproc 命令脚本:")
        print(script_text.rstrip())
        return "dry-run"

    if emit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path.write_text(script_text, encoding="utf-8")
        print("已生成 postproc 命令脚本: {}".format(script_path))
        return "脚本已生成: {}".format(script_path)

    return _run_standalone_postproc(wf, task, settings, out_dir)


def _run_boundary_postproc(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    settings: Dict[str, Any],
    timesteps: Sequence[str],
    out_dir: Path,
    quiet: bool = False,
) -> Path:
    run_dir = _require_run_dir(wf, settings, task["name"])
    script_text = _build_boundary_postproc_script(task, settings, timesteps)
    script_path = out_dir / "postproc_{}.txt".format(task["name"])
    log_path = out_dir / "postproc_{}.log".format(task["name"])

    binary = find_postproc_binary(
        settings.get("binary"), base_dir=wf.base_dir, run_dir=run_dir
    )
    if not quiet:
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
        extra_env=_postproc_env(settings),
    )
    if not quiet:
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
    if not quiet:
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


def _plot_target_dir(base_out_dir: Path, data_name: str, multiple: bool) -> Path:
    return base_out_dir / data_name if multiple else base_out_dir


def _execute_plot_variants(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    boundary_file: Path,
    base_out_dir: Path,
    data_names: Sequence[str],
) -> str:
    multiple = len(data_names) > 1
    for data_name in data_names:
        target_dir = _plot_target_dir(base_out_dir, data_name, multiple)
        if multiple:
            print("  物理量 '{}' 输出目录: {}".format(data_name, target_dir))
        conf = build_processing_config(
            wf, task, boundary_file, target_dir, data_name=data_name
        )
        _execute_plot_task(conf, task["type"])
    if multiple:
        return "输出目录: {} (物理量: {})".format(
            base_out_dir, ", ".join(data_names)
        )
    return "输出目录: {}".format(base_out_dir)


def _run_plot_task(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    dry_run: bool,
    emit_only: bool,
    boundary_file: Optional[Path] = None,
) -> str:
    merged = _merged_task(wf, task)
    timesteps = normalize_timesteps(merged["timesteps"])
    data_names = _task_data_names(merged)
    out_dir = _task_output_dir(wf, merged)
    settings = _build_postproc_settings(wf, merged)

    if boundary_file is not None:
        if not boundary_file.is_file():
            raise FileNotFoundError("边界量数据文件不存在: {}".format(boundary_file))
        return _execute_plot_variants(wf, merged, boundary_file, out_dir, data_names)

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

    generated_boundary_file: Optional[Path] = None
    if use_postproc:
        script_text = _build_boundary_postproc_script(merged, settings, timesteps)
        if dry_run:
            print("[dry-run] 将先运行 jorek2_postproc 生成边界量数据:")
            print(script_text.rstrip())
            raw_bf = merged.get("boundary_file")
            placeholder = resolve_path(raw_bf, wf.base_dir) if raw_bf else Path("<自动定位>")
            generated_boundary_file = placeholder
        else:
            generated_boundary_file = _run_boundary_postproc(
                wf, merged, settings, timesteps, out_dir
            )
    else:
        raw_bf = merged.get("boundary_file")
        if not raw_bf:
            raise WorkflowConfigError("任务 '{}' 缺少 boundary_file".format(task["name"]))
        generated_boundary_file = resolve_path(raw_bf, wf.base_dir)

    if dry_run:
        multiple = len(data_names) > 1
        for data_name in data_names:
            target_dir = _plot_target_dir(out_dir, data_name, multiple)
            conf = build_processing_config(
                wf,
                merged,
                generated_boundary_file,
                target_dir,
                data_name=data_name,
            )
            if multiple:
                print("[dry-run] 绘图任务参数 (物理量: {}):".format(data_name))
            else:
                print("[dry-run] 绘图任务参数:")
            print(_format_conf_summary(conf))
        return "dry-run"

    if generated_boundary_file is None or not generated_boundary_file.is_file():
        raise FileNotFoundError(
            "边界量数据文件不存在: {}".format(generated_boundary_file)
        )

    return _execute_plot_variants(
        wf, merged, generated_boundary_file, out_dir, data_names
    )


def _run_task(
    wf: WorkflowConfig,
    task: Dict[str, Any],
    dry_run: bool,
    emit_only: bool,
) -> str:
    if task["type"] == "jorek2_postproc":
        return _run_postproc_task(wf, task, dry_run=dry_run, emit_only=emit_only)
    return _run_plot_task(wf, task, dry_run=dry_run, emit_only=emit_only)


def _split_timesteps(timesteps: Sequence[str], workers: int) -> List[List[str]]:
    """Split sorted timesteps into at most ``workers`` contiguous chunks."""
    steps = sorted(set(timesteps), key=lambda item: int(item))
    if not steps:
        return []
    if workers <= 1 or len(steps) <= 1:
        return [steps]
    count = min(workers, len(steps))
    base, remainder = divmod(len(steps), count)
    chunks: List[List[str]] = []
    start = 0
    for index in range(count):
        size = base + (1 if index < remainder else 0)
        chunks.append(steps[start:start + size])
        start += size
    return chunks


def _prepare_parallel_generation_jobs(
    wf: WorkflowConfig,
    tasks: Sequence[Dict[str, Any]],
    workers: int,
) -> List[Dict[str, Any]]:
    """
    Prepare postproc generation jobs for parallel execution.

    Plot tasks using ``use_jorek2_postproc`` are split by timesteps into at
    most ``workers`` contiguous chunks (similar to the worker loop in JOREK's
    ``util/auto_spi_diagnostics.sh``).  Standalone ``jorek2_postproc`` tasks
    run as one job each.  In parallel mode generated data is written into
    isolated directories under each task's output directory to avoid filename
    collisions between concurrent processes.
    """
    jobs: List[Dict[str, Any]] = []
    for task in tasks:
        if not task.get("enabled", True):
            continue
        name = task["name"]

        if task["type"] == "jorek2_postproc":
            settings = _build_postproc_settings(wf, task, include_top_level=True)
            out_dir = _task_output_dir(wf, task)
            job_task = dict(task)
            if task.get("script") is None:
                settings = dict(settings)
                settings["postproc_dir"] = str(out_dir / "jorek2_postproc")
            jobs.append(
                {
                    "task_name": name,
                    "kind": "standalone",
                    "chunk_index": 0,
                    "chunk_steps": [],
                    "job_task": job_task,
                    "settings": settings,
                    "out_dir": out_dir,
                    "label": "{} (jorek2_postproc)".format(name),
                    "display_target": (
                        "(脚本内指定)"
                        if task.get("script") is not None
                        else settings.get("postproc_dir", DEFAULT_POSTPROC_DIR)
                    ),
                }
            )
        elif task.get("use_jorek2_postproc", False):
            merged = _merged_task(wf, task)
            timesteps = normalize_timesteps(merged["timesteps"])
            task_out = _task_output_dir(wf, merged)
            base_settings = _build_postproc_settings(wf, merged)
            for index, chunk in enumerate(_split_timesteps(timesteps, workers)):
                chunk_out = task_out / "jorek2_postproc" / "chunk_{}".format(index)
                settings = dict(base_settings)
                settings["postproc_dir"] = str(chunk_out / "postproc")
                job_task = dict(merged)
                job_task["timesteps"] = list(chunk)
                job_task.pop("boundary_file", None)
                jobs.append(
                    {
                        "task_name": name,
                        "kind": "boundary_chunk",
                        "chunk_index": index,
                        "chunk_steps": list(chunk),
                        "job_task": job_task,
                        "settings": settings,
                        "out_dir": chunk_out,
                        "label": "{} chunk {} [{}]".format(
                            name, index, ",".join(chunk)
                        ),
                        "display_target": settings["postproc_dir"],
                    }
                )
    return jobs


def _execute_parallel_job(wf: WorkflowConfig, job: Dict[str, Any]) -> Any:
    """Run one generation job (launches its own jorek2_postproc subprocess)."""
    if job["kind"] == "standalone":
        return _run_standalone_postproc(
            wf, job["job_task"], job["settings"], job["out_dir"], quiet=True
        )
    return _run_boundary_postproc(
        wf,
        job["job_task"],
        job["settings"],
        job["chunk_steps"],
        job["out_dir"],
        quiet=True,
    )


def _run_workflow_parallel(
    wf: WorkflowConfig,
    tasks: Sequence[Dict[str, Any]],
    workers: int,
) -> int:
    """Generate postproc data concurrently, then run plot tasks sequentially."""
    jobs = _prepare_parallel_generation_jobs(wf, tasks, workers)
    print("=" * 70)
    print(
        "并行模式: parallel_workers={}, 数据生成子任务数={}".format(workers, len(jobs))
    )
    omp_threads = wf.postproc.get("omp_num_threads")
    if omp_threads is not None:
        print("每个 jorek2_postproc 进程 OMP_NUM_THREADS={}".format(omp_threads))
    print("=" * 70)

    job_results: Dict[Tuple[str, int], Tuple[bool, Any]] = {}
    if jobs:
        # 每个工作线程内部启动独立的 jorek2_postproc 子进程；线程只负责调度等待
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {}
            for job in jobs:
                target = job.get(
                    "display_target",
                    job["settings"].get("postproc_dir", "(脚本内指定)"),
                )
                print("[并行] 提交 {} -> {}".format(job["label"], target))
                future = executor.submit(_execute_parallel_job, wf, job)
                future_map[future] = job
            for future in as_completed(future_map):
                job = future_map[future]
                key = (job["task_name"], job["chunk_index"])
                try:
                    value = future.result()
                    job_results[key] = (True, value)
                    print("[并行] 完成 {}".format(job["label"]))
                except Exception as exc:  # noqa: BLE001
                    detail = "{}: {}".format(type(exc).__name__, exc)
                    job_results[key] = (False, detail)
                    print("[并行] 失败 {}: {}".format(job["label"], detail))

    results: List[Tuple[str, str, str]] = []
    for task in tasks:
        name = task["name"]
        print("=" * 70)
        print("任务: {}  (type={})".format(name, task["type"]))
        print("=" * 70)
        if not task.get("enabled", True):
            detail = "enabled = false，已跳过"
            results.append((name, "SKIP", detail))
            print("○ 任务 '{}' 已禁用，跳过".format(name))
            continue

        if task["type"] == "jorek2_postproc":
            ok, value = job_results.get((name, 0), (False, "postproc 任务未执行"))
            detail = str(value)
            if ok:
                results.append((name, "OK", detail))
                print("✓ 任务 '{}' 完成: {}".format(name, detail))
            else:
                results.append((name, "FAIL", detail))
                print("✗ 任务 '{}' 失败: {}".format(name, detail))
            continue

        if task.get("use_jorek2_postproc", False):
            chunk_jobs = sorted(
                [job for job in jobs if job["task_name"] == name],
                key=lambda item: item["chunk_index"],
            )
            boundary_files: List[Path] = []
            failures: List[str] = []
            for job in chunk_jobs:
                ok, value = job_results.get(
                    (name, job["chunk_index"]), (False, "未执行")
                )
                if ok:
                    boundary_files.append(Path(value))
                else:
                    failures.append("chunk {}: {}".format(job["chunk_index"], value))
            if failures:
                detail = "; ".join(failures)
                results.append((name, "FAIL", detail))
                print("✗ 任务 '{}' 失败: {}".format(name, detail))
                continue
            try:
                if len(boundary_files) > 1:
                    merged_path = (
                        _task_output_dir(wf, _merged_task(wf, task))
                        / "boundary_quantities_merged.dat"
                    )
                    merge_boundary_quantity_files(boundary_files, merged_path)
                    print(
                        "  已合并 {} 个分块数据 -> {}".format(
                            len(boundary_files), merged_path
                        )
                    )
                    plot_boundary_file = merged_path
                elif boundary_files:
                    plot_boundary_file = boundary_files[0]
                else:
                    raise WorkflowConfigError(
                        "任务 '{}' 没有生成任何 postproc 分块数据".format(name)
                    )
                detail = _run_plot_task(
                    wf,
                    task,
                    dry_run=False,
                    emit_only=False,
                    boundary_file=plot_boundary_file,
                )
                results.append((name, "OK", detail))
                print("✓ 任务 '{}' 完成: {}".format(name, detail))
            except Exception as exc:  # noqa: BLE001
                detail = "{}: {}".format(type(exc).__name__, exc)
                results.append((name, "FAIL", detail))
                print("✗ 任务 '{}' 失败: {}".format(name, detail))
            continue

        try:
            detail = _run_plot_task(wf, task, dry_run=False, emit_only=False)
            results.append((name, "OK", detail))
            print("✓ 任务 '{}' 完成: {}".format(name, detail))
        except Exception as exc:  # noqa: BLE001
            detail = "{}: {}".format(type(exc).__name__, exc)
            results.append((name, "FAIL", detail))
            print("✗ 任务 '{}' 失败: {}".format(name, detail))

    print("=" * 70)
    print("工作流汇总:")
    for name, status, detail in results:
        print("  [{}] {}: {}".format(status, name, detail))
    print("=" * 70)
    return 0 if all(status != "FAIL" for _, status, _ in results) else 1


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

    workers = _parallel_workers(wf)
    if workers > 1 and not dry_run and not emit_only:
        return _run_workflow_parallel(wf, tasks, workers)
    if workers > 1:
        print(
            "[提示] parallel_workers={} 仅在正常执行时生效；"
            "当前 dry-run/emit-only 不拆分并行任务".format(workers)
        )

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
        workers = _parallel_workers(wf)
        if workers > 1:
            print("并行进程数 (parallel_workers): {}".format(workers))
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
