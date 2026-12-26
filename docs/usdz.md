# 从实录生成 USDZ 场景

在仓库根目录完成[安装与环境检查](installation.md)后，选择一段实录。直接生成场景可用下方的一键命令。需要查看中间结果、复用预处理文件或调整训练参数时，可分步执行。

## 一键生成场景

请将示例路径换成本机目录。在新终端中激活项目环境，并设置依赖根目录。如果服务器需要 CUDA 兼容库，将 `LINGXI_ENV_SCRIPT` 指向可信的环境初始化脚本。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.envs/alpasim_pipeline_environment"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export DEPS="$PWD/deps"
```

从下面的示例中选择一种。加上 `--background` 后，后台进程会自动准备数据、训练、导出场景、试渲染一帧并回读验证。命令行输出进程号（PID）后即可关闭终端。查看输出目录中的 `status.json` 确认任务是否完成。如需等待命令返回退出码，去掉 `--background`。

日志与输出目录同级，例如 `runs/drive-0001504.log`。请指定新目录，并确保对应的日志文件尚不存在。

### LingxiDrive

以 `0001504.clip` 为例，默认使用动态 Car2Sim。场景编号只用于选择实录，训练方案由 `training.recipe` 或 `--recipe` 决定。

```bash
export LINGXIDRIVE_ROOT=/data/LingxiDrive
alpasim-pipeline run --until usdz --background --recipe car2sim_lidarfree \
  --dataset lingxidrive --root "$LINGXIDRIVE_ROOT/0001504.clip" \
  --output runs/drive-0001504
```

将 `--root` 指向单段实录目录。请保留 `Data/`、`Map/calib.json`、`Map/pose.json` 和 `gt_info/Od/` 的大小写。[LingxiDrive 适配器](../src/data/lingxidrive.py)分别从 `TrafficlightSlave4K`、`LeftMiddle`、`RightMiddle` 和 `MiddleRear` 读取前、左、右、后四路图像。

如需对照静态背景，显式指定 `--recipe static_3dgut` 并改用新的输出目录，例如 `runs/drive-0001504-static`。静态方案不导出 OD 轨迹。

### LingxiPlanner

[LingxiPlanner 适配器](../src/data/lingxiplanner.py)还会读取 `LeftFront` 和 `RightFront`。将 `LINGXIPLANNER_ROOT` 指向包含 `.record.*` 目录的采集批次目录，`--root` 指向含 `calib.json` 的单段实录目录。

```bash
export LINGXIPLANNER_ROOT=/data/LingxiPlanner/PONY/2026-06-30_pony2806-LC13V-yutianfanhua-changsha
alpasim-pipeline run --until usdz --background \
  --dataset lingxiplanner --root "$LINGXIPLANNER_ROOT/20260630085756.record.00233" \
  --output runs/planner-00233
```

### 从 JSON 清单选择实录

已有[场景清单](../examples/scenes.json)时，使用 `--scenes` 和 `--sequence` 选择一项。下面的示例沿用前面设置的数据集环境变量。若仓库根目录下还没有 `runs/`，先执行 `mkdir -p runs`，再将 JSON 保存为 `runs/scenes.json` 即可使用。

```json
[
  {"dataset": "lingxidrive", "path": "${LINGXIDRIVE_ROOT}", "scene": "0001504.clip"},
  {"dataset": "lingxiplanner", "path": "${LINGXIPLANNER_ROOT}", "scene": "20260630085756.record.00233_clip00"}
]
```

```bash
alpasim-pipeline run --until usdz --background \
  --scenes runs/scenes.json --sequence 0001504.clip \
  --output runs/from-list-0001504
```

每次命令选择一项。若省略 `scene`，请将 `path` 直接指向实录目录，并用目录名选择场景。出现 `Matched 0 recordings` 时请核对清单中的名称。匹配多项时可加上 `--dataset`。只需设置选中实录所用的路径变量。Planner 名称中的 `_clip00` 可匹配原始 `.record.00233` 目录。帧范围包含 `start`，不包含 `stop`。详见[清单与适配器说明](datasets.md)。

## 训练输入与处理顺序

在[配置文件](../configs/config.yaml)中设置 `training.recipe`，或在各阶段传入相同的 `--recipe`。表中打勾的项目为必需输入，点云和语义标签由管线生成。

| 输入 | `car2sim_lidarfree`（默认） | `static_3dgut` |
|---|:---:|:---:|
| 每帧每路相机一张 JPEG 图像 | ✓ | ✓ |
| 帧时间和各相机实际采集时间 | ✓ | ✓ |
| 相机内参、畸变模型（`distortion_mode = 0`）及 4 个或 8 个畸变系数 | ✓ | ✓ |
| 相机外参（车体坐标系到相机坐标系的旋转和平移） | ✓ | ✓ |
| 自车位姿（`timestamp`、`pos`、按 XYZW 排列的单位四元数 `quaternion`） | ✓ | ✓ |
| 逐帧三维检测框、类别及跨帧一致的跟踪 ID | ✓ | — |
| SegFormer-B0 生成的逐像素语义标签 | ✓ | — |
| 包含道路点的视觉融合点云 | ✓ | — |
| 带颜色、尺度、不透明度和旋转的初始高斯点 | — | ✓ |
| 激光雷达点云及标定 | — | — |

1. [预处理模块](../src/data/prepare.py)读取实录、校正图像、写入并验证 NCore V4。静态方案导出相机和位姿，动态方案还会导出 OD 轨迹并检查标注覆盖情况。
2. 静态方案通过[时序三角化](../src/data/fusion.py)生成 `seed.ply`，无需分割。动态方案通过[分割脚本](../src/data/segmentation.py)调用 [SegFormer-B0](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/tree/main)，写入 Cityscapes 的 19 类语义标签并生成包含道路点的点云。分割默认使用 CPU，加上 `--segment-device cuda` 可切换到 GPU。复用已有模型时，请设置 `LINGXI_SEGMENTATION_PYTHON` 和 `LINGXI_SEGMENTATION_WEIGHTS`。
3. 两套方案都会生成 `inputs.json`。由于 PLY 文件格式不同，切换方案时需要重新准备输入。
4. [训练模块](../src/training/train.py)校验输入和配置，执行单卡训练、导出 USDZ、试渲染一帧并调用 AlpaSim 回读。指定 `--until usdz` 时流程到此结束，默认的 `run` 还会继续回放。

## 分步执行

为每条命令指定一个位于数据集之外的新输出目录。如果已生成场景，可直接[检查结果](#检查结果)。如需复用已有输入重新训练，将下方的 `--inputs` 路径替换为 `runs/drive-0001504/inputs.json`。

### 1. 检查实录

```bash
alpasim-pipeline inspect --dataset lingxidrive \
  --root "$LINGXIDRIVE_ROOT/0001504.clip" --output runs/inspect-0001504
```

在准备训练输入前，查看 `inspection.json` 中的帧数、相机数量、警告和错误。

### 2. 准备训练输入

```bash
alpasim-pipeline prepare --dataset lingxidrive \
  --root "$LINGXIDRIVE_ROOT/0001504.clip" --until inputs --cpu-only \
  --output runs/prepare-0001504
```

`prepare` 默认在几何处理后停止。使用 `--until ncore` 生成基础序列，使用 `--until inputs` 生成完整训练输入。若还要在 CPU 上校验官方训练配置，请改用 `run --cpu-only` 并省略 `--until inputs`。`--cpu-only` 与 `--until usdz` 不能同时使用。

下方目录中的 `…` 代表缓存标识，`<id>` 代表序列名称。实际路径以 `inputs.json` 为准。

```text
<output>/
├── inputs.json                 # 序列、相机及输入文件的绝对路径
├── inspection/                 # 原始场景记录和检查摘要
├── stages.json                 # 各阶段目录及缓存复用情况
├── status.json                 # 当前运行状态
├── runtime/                    # 外部进程的请求和日志
└── cache/
    ├── geometry/…/data/        # 校正图像及 manifest.json
    ├── ncore/…/data/           # NCore V4 基础序列及回读报告
    ├── seed/…/data/seed.ply    # 静态方案的初始高斯点
    ├── labels/…/data/          # 动态方案的分割标签及推理报告
    └── visual/…/data/          # 动态方案的 NCore V4 训练目录
        ├── <id>.ncore4.json
        ├── <id>.ncore4.zarr.itar
        ├── <id>.aux.sseg.zarr.itar
        └── fusion/fused_004.ply
```

将 `inputs.json` 传给 `--inputs`，并保留清单引用的所有文件。如果指定了 `--cache`，对应方案的中间结果会保存在该缓存目录下。

### 3. 预览配置并训练

```bash
alpasim-pipeline check --inputs runs/prepare-0001504/inputs.json \
  --official --output runs/check-0001504
alpasim-pipeline train --inputs runs/prepare-0001504/inputs.json \
  --output runs/train-0001504-30k
```

`check --official` 解析并校验配置。`train` 会再次校验配置，将产物路径写入 `runs/train-0001504-30k/artifact.json` 的 `usdz` 字段。一键命令还会在输出目录顶层生成 `scene.usdz`。

## 训练参数

修改 [configs/config.yaml](../configs/config.yaml) 中的 `training.presets.<recipe>`，或给 `run`、`train` 传入 `--iterations 30000` 临时覆盖步数。更改相机选择后请重新准备输入。详见[训练配置与参数来源](training.md)。

| 参数 | 动态 / 静态默认值 | 作用 |
|---|---|---|
| `iterations` | `30000` / `3200` | 优化器总步数。命令行 `--iterations` 优先。 |
| `seed` | `42` | 随机种子。 |
| `cameras` | `null` | 默认使用全部预处理相机。选择部分相机时填写逻辑名称，例如 `[camera_front, camera_left, camera_right]`。 |
| `advanced.densify_start`、`advanced.densify_end`、`advanced.densify_interval` | 自动缩放 / 固定为 500、25000、100 | 新增和重定位高斯点的起始步数、结束步数和间隔。各项均可单独覆盖。 |
| `advanced.max_gaussians` | `2300000` / `1000000` | 新增高斯点时的数量上限。 |
| `advanced.checkpoint_interval` | 均为 `null` | 默认只在训练结束时保存。指定间隔后自动调整到最接近的总步数正因数。 |
| `advanced.train_workers`、`advanced.val_workers` | `4`、`1` / `0`、`1` | 分别设置训练和验证数据的加载进程数。 |
| `advanced.log_interval` | `25` | 每隔多少步记录一次日志。 |
| `native` | `model.strategy.opacity_threshold: 0.005` | 透传当前 NuRec 版本支持的原生参数，使用完整的点分隔键名。 |

## 检查结果

后台任务完成后，查看 `runs/drive-0001504/` 下的文件。

| 相对路径 | 作用 |
|---|---|
| `status.json` | 确认 `status: complete` 和 `result.last_stage: usdz`。若任务失败，查看 `error`。 |
| `stages.json` | 已完成的预处理阶段、缓存路径和复用情况。 |
| `inputs.json` | 训练输入清单。再次训练时需保留引用的文件。 |
| `training/fit/logs/` | NuRec 训练日志。 |
| `training/fit/smoke/` | 用于确认场景可渲染的单帧图像。 |
| `training/verification/reader.json` | AlpaSim 读出的场景 ID、各路相机帧数和目标信息。 |
| `training/artifact.json` | 核对 `status: verified`、训练步数、原始产物路径和 SHA-256。 |
| `scene.usdz` | 最终场景文件，可能与训练产物互为硬链接。编辑前请先复制一份。 |

试渲染和回读用于确认场景可用。画质和驾驶表现需要另行评估。如果启动后没有状态文件，请先检查后台日志。详见[验证与故障排查](validation.md)和 [Alpamayo 2 闭环测试](closed-loop.md)。
