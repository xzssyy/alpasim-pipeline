# 验证与故障排查

按[安装说明](installation.md#安装本项目)安装依赖并激活项目环境后，在仓库根目录运行 `python -m unittest discover -s tests`。测试会生成所需的样例数据，不会启动 GPU 训练。

- NCore 读写测试需要 NVIDIA 提供的 NCore 运行环境。缺少相应模块时，测试会跳过这一项。
- 使用真实 USDZ 验证 AlpaSim 读取器时，需要同时设置 `LINGXI_TEST_ENV` 和 `LINGXI_TEST_USDZ`，分别指向环境配置文件和场景文件。

## 各阶段输出与验收标准

| 命令 | 优先检查的文件 | 验收标准 |
|---|---|---|
| `check-env` | 命令输出与退出码 | 本机配置、AlpaSim 和 NuRec 的 CPU 检查都通过，退出码为 0。此项不检查 GPU 或分割权重。 |
| `inspect` | `inspection.json`、`scene.json` | 每个选定相机都有有效的图像引用和时间戳，标定可用，位姿覆盖采集时间。另行检查警告和目标检测（OD）标注的可用性。 |
| `prepare` | `inputs.json`、`stages.json` | 几何预处理保留原始帧编号、相机位姿和各传感器独立的时间戳。按文件中的路径查看各阶段产物，避免修改已缓存的文件。 |
| `prepare --until ncore` | NCore 目录下的 `verification.json` | 官方读取器回读的 JPEG、相机内参中的像素中心、位姿图、时间戳和映射后的目标轨迹均与输入一致。即使回读成功，`dynamic_ready` 仍可能为 `false`。 |
| `prepare --until inputs` | 静态方案检查 `seed.ply`，动态方案检查 `inference.json`、`semantics.json`、`fusion/fusion.json` | 点云坐标均为有限值。动态方案还需确认语义标签回读后逐像素一致，且点云包含有效道路点。 |
| `check` | `resolved.yaml`、`overrides.json`，启用官方校验时还要看 `official.yaml` | 每一项参数覆盖都能追溯到来源。NuRec 解析出的训练计划与请求值一致。 |
| `train` | `fit/fit.json`、`verification/reader.json`、`artifact.json` | 训练达到指定步数，只生成一个新的目标 USDZ。试渲染图像能解码且并非纯色，AlpaSim 回读成功。仅有 `pending_reader` 状态时，验证尚未完成。 |
| `run --until usdz` | `scene.usdz`、`training/artifact.json`、`status.json` | 训练产物通过回读，运行状态为 `complete`，最后阶段为 `usdz`。此命令不启动回放或闭环。 |
| `verify` | `reader.json` | 场景 ID、传感器布局、曝光区间、元数据中的相机列表、运行时数据提供器和轨迹相互一致。可用 `--expected verification.json` 与 NCore 验证结果比对。 |
| `closed-loop --check-only` | `preflight.json` | `verified` 和 `driver_config_checked` 均为 `true`。核对场景标识、相机、模型和总步数。此时尚未推理。 |
| `closed-loop` | `status.json`、`rollout.json`、`navigation.jsonl`、`front.mp4` | [闭环记录](closed-loop.md#查看结果)中的控制步数与请求一致。预热后每个控制步都有规划和导航记录，前视视频包含初始帧。 |
| `replay` | `render/replay.json`、`front.mp4`、`video.json` | 原始分辨率 PNG 的帧序号连续，时间戳递增。视频解码后的帧数、尺寸和帧率与输入一致。 |
| `python tool/evaluate.py`（可选） | `quality.json` | 每张参考图像恰好匹配一张相同视角的回放图像，并通过几何和时间检查。查看逐帧错误以及被排除的偏移视角。 |

回读成功只能确认数据可读取且满足上述检查条件。判断动态物体运动是否正确，还需要核对目标轨迹。OD 轨迹数反映输入中的观测情况，当前验证过的 NuRec 版本至少需要两个时间戳才能对一条轨迹进行插值。比较 NCore 中的轨迹数与导出的动态对象数前，先看 `od_single_observation_tracks`。例如，缺少道闸杆标注时，无法从 OD 轨迹还原抬杆动作。

## 可选的重建质量评估

`run --until usdz` 不生成回放图像。需要图像评估时，先用 `replay` 渲染场景。[独立评估工具](../tool/evaluate.py)直接读取保存的图像，无需导入场景重建包。评估有自己的输出目录和运行状态。在仓库根目录运行 `python tool/evaluate.py --help` 查看参数。

以 [LingxiDrive 动态重建](usdz.md#lingxidrive)的输出为例，先沿实录轨迹渲染各路相机，再用校正后的图像做逐帧比较。Edge 闭环会改变自车位姿，闭环视频不适合作为同视角评估的输入。

```bash
RUN=runs/drive-0001504
alpasim-pipeline replay --usdz "$RUN/scene.usdz" --output "$RUN-replay"
MANIFEST=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["manifest"])' "$RUN/inputs.json")
python tool/evaluate.py --manifest "$MANIFEST" --replay "$RUN-replay/render/replay.json" --output "$RUN-quality"
```

在 `runs/drive-0001504-quality/quality.json` 中核对 `passed`、`matched` 和 `expected`。完整的 `0001504.clip` 应配对 4 路相机各 200 帧，共 800 对图像。这里衡量的是训练视角的重建质量，不能据此判断闭环驾驶是否成功。

### 图像配对

- 优先使用同一场景的 `replay.json`。旧版 NuRec 渲染目录只有 `color/<camera>/timestamps.json` 时，缺少可靠的场景标识，需要自行确认与原始轨迹相符。
- 按相机逻辑名称和导出时重新连续编号的帧序号配对，同时保留原始帧编号。曝光区间必须包含传感器采集时间，且区间宽度不超过 1 微秒。
- 参考图像使用本地校正后的 JPEG，渲染图像使用未缩放的 PNG。`quality.json` 中的 `source` 相对于校正图像清单所在目录，`render` 相对于回放目录。

### 指标与退出码

每组成功配对的图像权重相同。先逐帧计算指标，再对配对成功的帧取平均。

| 指标 | 计算方式与解读 |
|---|---|
| PSNR | 在 RGB 通道上计算峰值信噪比，单位为 dB。两张图像完全相同时，PSNR 为正无穷。报告将该值记为 `null`，并用 `identical` 标记或计数。 |
| SSIM-Y | 在亮度通道计算结构相似性，使用 11 × 11、标准差为 1.5 的高斯窗口，只统计窗口完整覆盖的区域。 |
| Sobel | 用渲染图与参考图的平均梯度幅值之比辅助判断纹理变化。 |
| LPIPS | 当前未启用。 |

| 退出码 | 含义 |
|---|---|
| `0` | 所有图像完整配对，检查通过。 |
| `1` | 存在缺失或无效配对。即使报告中有部分得分，整次评估仍判为失败。 |
| `2` | 参数、文件或依赖出错。 |

## 故障排查与重试

1. 先检查 `status.json` 和对应阶段的日志。`inspect` 发现数据错误时返回 `1`，参数或读写错误时返回 `2`。其他流程命令失败时也会返回非零退出码。若进程中断后没有完成记录，或状态一直停留在 `running`，应按未完成处理。
2. 重试时指定新的 `--output` 目录，保留原来的 `--cache`。只有阶段缓存键和文件摘要都匹配时，程序才会复用结果。缓存键涵盖源数据元信息、选中图像的字节内容、代码版本、主环境依赖版本和相关上游产物。修改标定或选帧范围会使下游缓存失效。
3. 相同输入和配置的实验可复用几何预处理、NCore、语义标签和视觉融合结果。若还要使用 `inputs.json` 中的路径，请保留相应缓存。原地升级外部运行环境后，尤其是依赖内容发生变化但版本号和路径都未变时，建议换用新缓存。
4. 复用预处理缓存不会恢复优化器状态。重新训练要使用新目录。如需从检查点继续，请参考[断点恢复与追加训练](training.md#断点恢复与追加训练)。流程会拒绝手动注入的检查点路径，以及不完整或无法唯一确定的最终产物。
5. 遇到模块导入错误时，先核对该阶段使用的解释器和[环境配置](../configs/config.yaml)中的本地路径。缺少 NVIDIA 库时，应修正对应运行环境的路径，避免把整套训练依赖装进轻量数据检查环境。
