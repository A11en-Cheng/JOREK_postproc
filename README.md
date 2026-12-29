# JOREK Post-Processing Package (`jorek_postproc`)

一个用于处理、分析和可视化 **JOREK 等离子体边界量数据** 的高可扩展 Python 工具包。通过此库，你可以将 JOREK 复杂的非结构化边界点云数据重整为结构化网格，并自动生成高质量的三维可视化图像与能量沉积分析报告。

## 核心功能

- 📊 **数据IO与重整化**：解析 `.dat` 格式边界量文件，支持重心排序与含 X 点（X-points）的复杂剖分。
- 🗼 **装置位形掩膜提取**：内置 **EXL50U**、**ITER** 真实装置几何掩膜，方便分部件观测（UO, LO, UI, LI等）。
- 🎨 **高级 3D 可视化**：支持表面图 (Surface) 与散点图 (Scatter)，自动标记最值，自由调节观测视角与渲染上限。
- ⚙️ **能量分析与终端CLI**：内建热通量运算功能，支持从命令行一键出图，流水线自动化处理多时间步。

## 安装指南

使用 `pip` 本地安装以进入开发模式：

```bash
# 确保你位于项目根目录，有 setup.py 和 pyproject.toml
pip install -e .
```

## 快速入口

- **完整说明书**: 请参阅 [`USAGE_GUIDE.md`](USAGE_GUIDE.md)。
- **示例代码**: 可运行 `python -m jorek_postproc.example` 快速验证。
- **CLI命令范例**:
  ```bash
  python -m jorek_postproc.cli -f boundary_data.dat -t 4200 -n heatF_tot_cd --log_norm
  python -m jorek_postproc.cli -f boundary_data.dat -t 4200 --mode plot_set \
      --use_jorek_h5 4200 --plane 1 --field psi
  ```

在 `plot_set` 模式下，`--use_jorek_h5 TIME` 会从命令调用目录读取
`jorek{TIME:06d}.h5`，并使用 `--plane`（1-based）和 `--field` 在左图叠加 JOREK 场。
例如 `--use_jorek_h5 15800 --plane 9 --field rho` 会读取当前目录的
`jorek015800.h5`。`--iplane` 是 `--plane` 的兼容别名；HDF5 支持可通过
`pip install -e '.[hdf5]'` 安装。

## 工作流配置模式（TOML）

需要一次生成多种图，或先调用 JOREK 的 Fortran `jorek2_postproc` 生成数据再绘图时，
可以把任务参数写入工作目录下的 TOML 文件（完整示例见
[`workflow.example.toml`](workflow.example.toml)），然后一条命令执行：

```bash
python -m jorek_postproc run workflow.toml --list       # 查看任务列表
python -m jorek_postproc run workflow.toml --dry-run    # 只打印计划与 postproc 命令脚本
python -m jorek_postproc run workflow.toml              # 执行全部任务
python -m jorek_postproc run workflow.toml --only heatflux_2d
python -m jorek_postproc run workflow.toml --emit-only  # 只生成 postproc 命令脚本文件
```

- 支持的任务类型：`plot_set`（2D 展开图）、`standard`（3D surface/scatter）、
  `energy_impact`、`jorek2_postproc`（任意 Fortran postproc 命令脚本）。
- 每个任务可设置 `enabled = true/false`（默认 `true`），设为 `false` 时执行时会跳过该任务。
- 2D 展开图（`plot_set` / `energy_impact`）默认使用弧长 `use_arc_length = true` 作为 Y 轴，
  弧长由 R/Z 计算，不需要 `theta` 列；需要极向角时可在任务中设 `use_arc_length = false`
  （CLI 使用 `--no_arc_length`）。
- 单个任务可用 `data_names = ["heatF_total", "heatF_tot_cd", "heatF_tot_cv"]`（与 `data_name` 互斥，
  也兼容 `data_name` 写成数组）一次生成包含全部物理量列的 postproc 数据并分别绘图；
  多物理量时各物理量图输出到 `<任务输出目录>/<data_name>/` 子目录。
- 绘图任务设置 `use_jorek2_postproc = true` 时，会先在 `[jorek2_postproc].run_dir`
  中调用 `jorek2_postproc` 生成边界量数据，再自动定位产物并绘图；此时
  `boundary_file` 可省略（`[jorek2_postproc]` 的 `expressions`、`boundary_args`、
  `nsub_bnd` 等可配置 postproc 行为）。
- `jorek2_postproc` 可执行文件查找顺序：配置项 `binary` → 环境变量
  `JOREK2_POSTPROC` → `PATH` → `~/JOREK_code/*/jorek2_postproc`。若尚未编译，
  可在 JOREK 仓库中执行 `make jorek2_postproc`。
- `[jorek2_postproc] parallel_workers = N` 可开启进程级并行数据生成：
  `use_jorek2_postproc = true` 的任务会按时间步拆分为至多 N 个连续分块，
  分别启动独立的 `jorek2_postproc` 进程（类似 JOREK
  `util/auto_spi_diagnostics.sh`），完成后自动合并为
  `<任务输出目录>/boundary_quantities_merged.dat` 再绘图；并行模式下分块数据写入
  各任务输出目录下的 `jorek2_postproc/` 隔离目录，避免冲突。
  还可用 `omp_num_threads` 为每个 postproc 进程设置 `OMP_NUM_THREADS`。
- 相对路径一律相对于 TOML 配置文件所在目录解析；`timesteps` 支持数组和
  `"起:止[:步长]"` 范围写法。

## 目录结构

- `jorek_postproc/`: 核心包，包含 IO、重整(Reshaping)、位形(Geometry)、绘图(Plotting) 等模块
- `tests/`: 单元测试，可通过 `pytest tests/` 运行
- `redundent/`: 用于存放历史临时开发和探索性脚本（即将弃用或仅作参考）
- `USAGE_GUIDE.md`: 本包的使用手册、API示例及CLI命令说明
