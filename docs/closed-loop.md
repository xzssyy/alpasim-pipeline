# Alpamayo 2 闭环测试

接入已安装的 Edge 或 Super，让模型在 AlpaSim 中控制自车并导出前视视频。开始前请先[配置环境](installation.md)，准备好 [USDZ 场景](usdz.md)。

## 设置模型路径

在仓库根目录检查[项目配置](../configs/config.yaml)，按所选模型设置与默认位置不同的路径。

| 路径 | Edge | Super |
|---|---|---|
| 模型环境的 Python 可执行文件 | `LINGXI_EDGE_PYTHON` | `LINGXI_SUPER_PYTHON` |
| 包含 `src/` 的模型 SDK 根目录 | `LINGXI_EDGE_ROOT` | `LINGXI_SUPER_ROOT` |
| 包含模型配置、分词器、权重索引和全部权重分片的目录 | `LINGXI_EDGE_WEIGHTS` | `LINGXI_SUPER_WEIGHTS` |

将下面的 Edge 示例路径改为本机路径。使用 Super 时，改用表格中 Super 列的三个环境变量，并设置 `MODEL=super`。

```bash
export LINGXI_EDGE_PYTHON=/work/envs/alpamayo2-edge/bin/python
export LINGXI_EDGE_ROOT=/work/src/alpamayo2-edge
export LINGXI_EDGE_WEIGHTS=/work/models/Alpamayo2-Edge
MODEL=edge
SCENE="$PWD/runs/drive-0001504/scene.usdz"
```

新开终端时，先[激活项目环境并设置依赖路径](installation.md#复用已有依赖)。启动前确认 `SCENE` 指向本次训练生成的文件。对于动态 Car2Sim，可在 `runs/drive-0001504/training/verification/reader.json` 查看 `scene_id`、`frame_counts` 和 `traffic_objects`，并与输入清单核对。

## 检查驾驶模型和场景

```bash
alpasim-pipeline check-env --model "$MODEL"
alpasim-pipeline closed-loop --usdz "$SCENE" --model "$MODEL" \
  --check-only --output "runs/check-$MODEL"
```

`--check-only` 在 CPU 上读取场景、检查权重分片并解析 Driver 配置。启动 GPU 仿真前，请查看输出目录中的 `preflight.json`。

- 场景必须包含前视、左视和右视相机。若提供左前和右前相机，需同时提供两路。
- 如需同时校验场景 ID 和文件摘要，将 `--usdz "$SCENE"` 换成 `--artifact runs/drive-0001504/training/artifact.json`。
- 每次检查或运行都要为 `--output` 指定一个新目录。

## 运行仿真

```bash
alpasim-pipeline closed-loop --usdz "$SCENE" --model "$MODEL" \
  --navigation "Continue straight. Stay in your current lane." \
  --output "runs/$MODEL-straight"
```

| 参数 | 作用 |
|---|---|
| `--navigation "Continue straight. Please use the leftmost lane."` | 要求自车沿最左侧车道直行。 |
| `--navigation "Continue straight, then make a U-turn in {distance} meters." --distance 100` | 要求直行 100 米后掉头。Driver 会从 100 米中扣除自首次规划以来已行驶的距离。 |
| `--driver-gpu 1` | 在 GPU 1 上运行模型。默认与渲染共用 `environment.gpu` 指定的 GPU。 |
| `--steps 79` | 指定 10 Hz 下的总步数，包含 22 步预热。总步数最少为 24，默认上限由场景时长和相机帧数决定。 |

默认使用场景能容纳的完整控制步。AlpaSim 从所选相机中最早的首帧曝光结束时刻开始计算，轨迹结束边界不包含在有效范围内。预检还会按所选相机的最少帧数限制步数。指定的 `--steps` 超出范围时，程序会在仿真前报错。

以完整的 `0001504.clip` 为例，四路相机各有 200 帧，Edge 使用前、左、右三路。首帧曝光结束到最后有效位姿相隔 19,899,999 微秒，在 10 Hz 下可执行 198 个完整控制步。前 22 步使用实录历史，随后由模型规划 176 次。闭环视频包含初始帧，共 199 帧。按实录轨迹回放时仍有 200 帧。

## 查看结果

确认 `status.json` 中的状态为 `complete`。将每次规划收到的导航指令与视频和轨迹对照，判断模型是否按指令行驶。

| 文件 | 内容 |
|---|---|
| `status.json` | 查看 `result.steps` 和 `result.plans`，确认仿真步数与实际规划次数 |
| `front.mp4` | 闭环前视视频，包含实录历史阶段 |
| `navigation.jsonl` | 每次规划的指令、时间戳和累计行驶距离 |
| `rollout.json` | `plans` 中的规划轨迹、`controller` 中的控制反馈、前视帧索引和仿真日志路径 |
| `rollout.asl` | 原始仿真日志，位置见 `rollout.json` 的 `asl` 字段 |

闭环命令在前台运行。服务启动期间查看 `renderer.log`、`driver.log` 和 `controller.log`。进入仿真后可用 `wc -l runs/edge-straight/navigation.jsonl` 查看已完成的规划次数，并在 `runtime.log` 中查看仿真进度。

运行 Edge 时，Driver 可能提示未找到 Super 等其他模型的可选模块。请核对 `driver.log` 中是否出现 `Initialized alpamayo2_edge model`，再确认 `navigation.jsonl` 持续新增记录。若 Edge 本身加载失败，请检查三个 `LINGXI_EDGE_*` 路径。
