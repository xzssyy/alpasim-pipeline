# NuRec 场景重建训练

在[配置文件](../configs/config.yaml)中设置 `training.recipe`，也可在 `prepare`、`check`、`train` 和 `run` 命令中用 `--recipe` 临时指定。各阶段必须使用同一套方案。切换方案时需要重新准备输入，`resume` 沿用原任务的方案。

| 配置项 | `car2sim_lidarfree`（默认） | `static_3dgut` |
|---|---|---|
| 重建内容 | 静态背景和基于 OD 轨迹建模的交通对象 | 仅静态背景 |
| NuRec 配置文件 | `configs/apps/prod/Hyperion-8.1/car2sim_lidarfree.yaml` | `configs/experimental/3dgut/3dgut_colmap.yaml` |
| 默认训练步数 | 30,000 | 3,200 |
| 初始点云 | 4 厘米体素，包含 RGB 和语义标签 | 6 厘米体素，包含颜色、初始不透明度 0.35、尺度和旋转 |
| 高斯点增密 | 从第 500 步到第 25,000 步，每 100 步更新一次，随总步数按比例调整 | 固定为第 500 步到第 25,000 步，每 100 步更新一次。默认训练在第 3,200 步结束。 |
| 高斯点数量上限 | 2,300,000 | 1,000,000 |
| 训练和验证数据加载进程数 | 4 和 1 | 0 和 1 |
| 随机种子和不透明度阈值 | 42 和 0.005 | 42 和 0.005 |

使用 Python 和 PyYAML 即可在 CPU 上预览训练计划和参数来源。预览不会启动优化器。NuRec 使用独立的 Python 解释器执行官方配置校验和 GPU 训练。

## 预览训练配置

在仓库根目录运行下方示例，并指定新的输出目录。示例先按 10,000 步自动计算训练计划，再手动将高斯点增密的结束步数设为 8,000。

```python
from alpasim_pipeline.training.recipe import resolve_recipe

preview = resolve_recipe(
    "configs/config.yaml",
    overrides={"iterations": 10000, "advanced": {"densify_end": 8000}},
    output="runs/preview-10k",
)
print(preview["native"]["model.strategy.add.end_iteration"])
print(preview["sources"]["model.strategy.add.end_iteration"])
```

查看 `resolved.yaml`，可以确认最终生效的配置、样本数、启动参数、相机选择和各项校验的启用状态。`overrides.json` 逐项记录参数来源。

训练前可分别执行以下三项检查。

| 检查方式 | 检查内容与所需输入 |
|---|---|
| 本地预览 | 校验基础参数和高级参数的类型、各训练阶段的步数范围、由流程统一管理的字段以及配置冲突。未提供预处理结果时，默认按 LingxiDrive 的四路相机配置预览。 |
| `official=True` | 由 NuRec 加载选定的官方训练配置，合并覆盖参数并校验字段类型。需提供运行环境、NCore 路径和相机名称。校验进程会隐藏 CUDA 设备，并将结果写入 `official.yaml`。 |
| `validate_inputs=True` | 核对实录、相机顺序、校正图像、已验证的 NCore 文件和对应方案的点云。动态方案还会检查 OD 轨迹和语义分片，静态方案检查仅含相机的序列和初始高斯点。训练前始终执行这项检查。 |

## 设置训练参数

### 基础参数

两套方案共用 `training.cameras`、`training.point_cloud` 和 `training.seed`。各自的 `iterations`、`advanced` 和 `native` 在 `training.presets.<recipe>` 下设置。

| 字段 | 说明 |
|---|---|
| `iterations` | 动态方案默认 30,000 步，静态方案默认 3,200 步。从头训练时使用单张 GPU，训练一轮，每批一个样本，因此优化器步数等于样本数。 |
| `point_cloud` | 使用 `visual` 时，动态方案生成 `fusion/fused_004.ply`，静态方案生成 `seed.ply`。外部点云和激光雷达（LiDAR）目前只预留接口，选择这两种来源会在训练前报错。 |
| `cameras` | 设为 `null` 时使用预处理得到的全部视角。也可指定相机逻辑名称列表，在预处理阶段选取部分相机。预处理和训练必须使用同一份训练配置。训练后的单帧试渲染优先使用 `camera_front`，未选中前视相机时使用列表中的第一路。 |
| `seed` | 随机种子，默认为 42。 |

### 训练步数与高级参数

静态 3DGUT 使用固定的增密计划。下表以动态 Car2Sim 为例。修改总步数后，解析器会按比例调整 MCMC 新增和重定位高斯点的起止步数、更新间隔、高斯点不可见的最长步数、外观和形变训练的等待步数、语义损失的启用步数，以及后处理的预热和衰减步数。

学习率、图像几何参数、物体数量和高斯点数量上限保持不变。NuRec 根据最终生效的样本数计算依赖该数值的其他参数。

| 参数 | 30,000 步 | 10,000 步 | 手动设置字段 |
|---|---:|---:|---|
| 开始新增和重定位高斯点 | 500 | 167 | `advanced.densify_start` |
| 停止新增和重定位高斯点 | 25,000 | 8,300 | `advanced.densify_end` |
| 更新间隔 | 100 | 33 | `advanced.densify_interval` |
| 停止扰动 | 30,000 | 10,000 | `native.model.strategy.perturb.end_iteration` |
| 高斯点数量上限 | 2,300,000 | 2,300,000 | `advanced.max_gaussians` |

总步数达到 1,000 步时，自动计算的增密结束步数取最接近的整百步。总步数不足 1,000 步时，取最接近的整数步。如果某个阶段的起止步数和更新间隔无法安排一次有效更新，训练前检查会报错。

`advanced.train_workers` 和 `advanced.val_workers` 分别设置训练集和验证集的数据加载进程数。`advanced.log_interval` 设置日志记录间隔。

### 检查点保存间隔

NuRec 26.10 要求优化器总步数能被检查点保存间隔整除。两套方案的默认值均为 `null`。从头训练时默认使用 `trainer.max_steps=-1`，训练一轮，仅在结束时保存检查点。如需中途恢复，请在启动前设置 `advanced.checkpoint_interval`，例如动态方案填 `2500`，静态方案填 `800`。定期保存和续训都会设置总步数上限并保留优化器状态。若间隔无法整除总步数，解析器会选择最接近的正因数；距离相同时优先选择较大的间隔。

例如，总步数为 10,000 步，指定每 3,000 步保存一次，实际间隔会调整为 2,500 步。在预览结果中，`checkpoint_requested` 是指定间隔，`checkpoint_interval` 是实际间隔。每轮训练结束时保存检查点的选项始终开启。

### 断点恢复与追加训练

`resume` 读取原任务的 `inputs.json` 和 `training/fit/request.json`。请使用可信的原任务目录，其中必须恰好有一个 `training/fit/runs/*/checkpoints/last.ckpt`。单独运行 `train` 时，相关路径没有 `training/` 前缀。请保留原文件和缓存，等待检查点写入完成再恢复。

- 断点恢复时省略 `--iterations`，沿用原目标步数和训练计划。最近一次保存之后的步骤会重新执行。若首次保存前就中断，可通过 `train --inputs` 复用预处理结果，从头训练。
- 追加训练时用 `--iterations` 指定更大的累计目标步数。解析器根据原配置重新计算自动参数，保留手动设置。恢复后的优化器可能沿用原学习率衰减进度，已完成的步骤也不会重跑，因此结果可能与按新目标从头训练不同。运行环境由当前 `--config` 提供。
- 省略 `--output` 时，程序在原目录同级创建 `<original>-resume-<target>`，不会覆盖已有目录。若再次中断，请将 `--run` 指向最近一个含完整检查点的任务目录。
- 恢复时会校验原场景、相机、路径、实际步数和优化器状态，任一检查失败即停止。续训信息见新目录中 `training/fit/request.json` 和 `training/artifact.json` 的 `continuation` 字段。试渲染和 AlpaSim 回读均通过后，才会在顶层生成 `scene.usdz`。

### 透传 NuRec 原生参数

在 `training.presets.<recipe>.native` 下使用以点分隔的 NuRec 参数名。按实际类型填写 YAML 值，无需添加 Hydra 前缀。以下片段放在 `training.presets.car2sim_lidarfree` 下。

```yaml
iterations: 10000
advanced:
  densify_end: 8000
native:
  model.strategy.opacity_threshold: 0.005
```

解析器先将命令行参数合并到训练配置，再按步数生成训练计划，最后依次应用 `advanced` 和 `native` 中的设置。原生参数可以覆盖自动计算的值。如果两个手动设置彼此冲突，例如同时指定 `advanced.densify_end: 8000` 和 `native` 下的 `model.strategy.add.end_iteration: 9000`，解析器会报错并指出两个参数的来源。

运行目录、输入路径、训练模式和单卡训练步数由流程统一管理。可用的原生参数取决于已安装的 NuRec 版本。首次使用某个字段前，先执行官方配置校验。

## 启动训练并验证结果

从实录生成并验证 `scene.usdz` 时，使用 [`alpasim-pipeline run --until usdz`](usdz.md#一键生成场景)。已有完整的 `inputs.json` 时，使用 [`alpasim-pipeline train`](usdz.md#3-预览配置并训练)。[`run` 命令](../src/pipeline/runner.py)也可依次执行预处理、训练和回放。使用 `--config` 指定配置文件，默认读取 `configs/config.yaml`。

### 准备运行环境

[设置 `DEPS` 或各运行环境的路径](installation.md#复用已有依赖)。[配置文件](../configs/config.yaml)中的 `environment` 从当前进程读取这些变量。启动器需要已解包的 NuRec 26.10 Linux x86-64 发行包及其自带的 Python 解释器和动态加载器。请保留 Python 解释器的符号链接，确保能识别随包提供的虚拟环境。每次调用都会在对应阶段的目录下单独记录日志。

### 通过 Python 调用训练

训练接口接收已验证的输入字典。所有文件和目录均使用绝对路径。

| 字段 | 内容 |
|---|---|
| `sequence_id` | 实录序列标识 |
| `cameras` | 按预处理顺序排列的相机名称列表 |
| `manifest` | 校正图像清单路径 |
| `ncore` | NCore 目录或元数据 JSON 文件路径 |
| `fused_ply` | 视觉融合点云路径，仅动态方案使用 |
| `seed_ply` | 初始高斯点文件路径，仅静态方案使用 |

[`training/train.py`](../src/training/train.py) 提供 `check(profile, inputs, output, environment, official=True)` 校验输入并调用官方解析器，`train(profile, inputs, output, environment)` 执行 GPU 训练和场景回读。`output` 应为指向新目录的 `Path` 对象。

[`training/nurec.py`](../src/training/nurec.py) 的底层接口 `fit` 负责训练和试渲染。需要完整验证时请使用 `train`。`alpasim_pipeline.trainers.recipe` 和 `alpasim_pipeline.trainers.nurec` 保留旧版导入路径。

### 检查训练产物

1. 训练进程从 Lightning 读取优化器实际完成的步数，确认本次运行只生成一个新的 `runs/*/artifacts/last.usdz`，并试渲染所选视角的中间帧。
2. 主进程对 USDZ 归档执行 CRC 校验，并解码试渲染生成的 PNG 图片。训练中断或复用旧输出目录都无法通过上述检查。
3. `fit.json` 中的 `pending_reader` 表示仍待 AlpaSim 验证。请查看训练输出目录中的 `verification/reader.json` 和 `artifact.json`，确认场景标识、传感器布局、目标数量和最终验证状态。

### 兼容性与结果解释

兼容层对局部投影和传感器坐标变换使用 float32，对全局坐标变换使用 float64。如果原始曝光区间长度为零，兼容层会在原始位姿时间范围内构造一个包含实测时间戳、长度为 1 微秒的区间。这个区间仅用于保留实测时间戳，不能据此推断相机的真实曝光时长。

离线训练禁用 LPIPS，该指标在结果中记录为 `null`。更换 NuRec 版本后，应重新测试配置解析、训练进程和场景回读。
