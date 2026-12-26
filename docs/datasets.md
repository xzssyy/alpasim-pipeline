# 数据集适配器

LingxiDrive 和 LingxiPlanner 各有一个读取器，负责将一段实录数据转换成带有版本号的 [SceneRecord](../src/data/schema.py)。读取器解析元数据、检查 JPEG 文件引用，并保留原始标定参数和位姿。图像路径均相对于实录目录。只要内部目录结构不变，整体移动一段实录数据后，图像引用仍然有效。

## 多场景输入清单

一份 `scenes.json` 可以混合选择 LingxiDrive 和 LingxiPlanner 的多段实录。顶层是一个非空数组，每项对应一段实录。读取器按数组顺序处理，保留各自的标定、时间戳和位姿，不会将多段轨迹拼接成一个场景。

下面的示例先读取一段 LingxiDrive，再读取一段 LingxiPlanner，最后读取另一段 LingxiDrive 的前 20 帧。请将示例路径替换为本机目录。

```json
[
  {"dataset": "lingxidrive", "path": "/data/LingxiDrive", "scene": "0000540.clip"},
  {"dataset": "lingxiplanner", "path": "/data/LingxiPlanner/PONY/2026-06-30_pony2806-LC13V-yutianfanhua-changsha/20260630085756.record.00233"},
  {"dataset": "lingxidrive", "path": "/data/LingxiDrive/0000541.clip", "start": 0, "stop": 20}
]
```

### 字段和路径规则

| 字段 | 类型 | 要求 |
|---|---|---|
| `dataset` | 字符串 | 必填。使用已注册的小写标识 `lingxidrive` 或 `lingxiplanner`，决定数据集配置和读取器。 |
| `path` | 字符串 | 必填。可以是单段实录目录，也可以是包含实录的上级目录。相对路径以 JSON 所在目录为基准。 |
| `scene` | 字符串 | 当 `path` 指向上级目录时必填。若直接指向单段实录，可以省略，此时以实录目录名为准。填写时须与实录匹配。数字名称也要加引号。 |
| `start` | 整数 | 可选。帧按时间排序后的起始序号，从 0 开始，包含该帧。 |
| `stop` | 整数 | 可选。结束序号，不包含该帧，必须大于 `start`。省略帧范围时沿用数据集配置，默认读取整段。 |

推荐直接填写实录路径，尤其是不同采集批次存在同名目录时。选择父目录时，适配器按以下规则定位场景。

- LingxiDrive 可用 `0000540.clip`、`0000540` 或简写 `000540` 选中同一段实录。若有多个匹配目录，会报告歧义。
- LingxiPlanner 可从实录父目录、平台目录或平台上一级查找。`20260630085756.record.00233`、`20260630085756.record.00233_clip00` 和 `lingxi_20260630085756_00233_clip00` 对应同一段原始实录。`_clip00` 是已有导出名称的后缀，不能据此推算其他分段。需要截取帧时请使用 `start` 和 `stop`。

### 校验与读取

1. [JSON Schema](scenes.schema.json) 定义第 1 版清单的结构和字段类型。可以复制[完整示例](../examples/scenes.json)后修改。`load_metadata()` 只读取 JSON，检查字段、重复键、重复条目和帧范围，无需访问数据目录。
2. `load_adapters()` 选择对应的读取器并定位实录。找不到实录、目录结构与数据类型不符、同名匹配不唯一、同一数据集内场景名重复，或不同条目指向同一实录时会报错。即使帧范围不同，每段实录也只能在清单中出现一次。
3. 调用每个读取器的 `read_sequence()` 得到统一的 `SceneRecord`。此时才读取帧级元数据并检查实际帧数。请查看检查摘要中的错误和警告，再决定是否继续预处理。

```python
from alpasim_pipeline.data import load_adapters, load_metadata
from alpasim_pipeline.data.inspection import summarize

manifest = "examples/scenes.json"
entries = load_metadata(manifest)
print("Recordings", len(entries))

for (dataset, name), reader in load_adapters(manifest).items():
    scene = reader.read_sequence()
    report = summarize(scene)
    print(dataset, name, scene.sequence_id, report["frame_count"], report["status"])
```

在[项目配置](../configs/config.yaml)中使用 `adapter: auto` 时，程序根据清单里的 `dataset` 字段选择读取器。相机映射由各读取器提供。运行示例前，请设置 `LINGXIDRIVE_ROOT` 和 `LINGXIPLANNER_ROOT`。`load_metadata()` 会保留变量引用，直到定位实录时才展开。命令行可用 `--scenes examples/scenes.json --sequence 0000540.clip` 选择一段实录。

这一步只读取和检查输入。训练步数等参数由[训练配置](training.md)管理。清单不包含这些参数，也不会启动训练。现有 `train --inputs` 继续使用预处理后的单场景 `inputs.json`。

## 数据处理模块

[`data/prepare.py`](../src/data/prepare.py) 负责从实录到 `inputs.json` 的转换。原始数据读取和检查不依赖 NVIDIA 环境。写入 NCore 和语义分片时，项目通过 [environment](../src/environment/) 调用对应的外部运行环境。

| 文件 | 职责 |
|---|---|
| `prepare.py` | 选择相机，执行几何处理和 NCore 导出，按所选训练方案准备输入并写入清单。 |
| `schema.py`、`inspection.py` | 定义统一场景记录，汇总各传感器的时间、位姿范围和标注缺失情况。 |
| `__init__.py`、`base.py`、`fields.py` | 选择数据集适配器，校验各数据集共用的字段和观测数据。 |
| `lingxidrive.py`、`lingxiplanner.py` | 按各自的目录结构和时间戳规则读取实录数据。 |
| `geometry.py`、`rectify.py` | 转换坐标系、插值位姿、校正图像畸变并生成图像清单。 |
| `ncore.py` | 写入 NCore 序列，再用官方读取器回读并核对图像、位姿和目标轨迹。 |
| `segmentation.py` | 生成语义分割标签，写入并校验语义分片。 |
| `inputs.py`、`fusion.py` | 核对数据来源，选择点云生成方式，通过三角化生成带语义标签的点云或用于初始化的高斯点。 |

各处理阶段的工作进程按需加载依赖库。单独使用数据读取器时，只需安装 PyYAML 即可在 CPU 上运行。

## 选择输入数据

| 配置字段 | 含义 |
|---|---|
| `adapter` | 已注册的适配器名称，目前可选 `lingxidrive` 或 `lingxiplanner`。 |
| `root` | 单段实录目录，或直接包含多个实录子目录的父目录。YAML 中的相对路径以配置文件所在目录为基准，命令行中的相对路径以当前工作目录为基准。 |
| `sequence` | 要读取的单个子目录名。若 `root` 已指向该段实录，可省略此项。纯数字名称在 YAML 中应加引号，以保留前导零。 |
| `start`、`stop` | 将帧目录名按数值排序后，从 0 开始计数。选取范围包含 `start`，不含 `stop`。将 `stop` 设为 `null` 可读取到最后一帧。范围为空或越界时会报错。 |
| `cameras` | 按顺序列出各相机的原始名称 `source` 和逻辑名称 `name`，两类名称各自不能重复。`width` 和 `height` 是后续输出图像的目标宽高，单位为像素，取值为正整数。数据检查阶段不改变原图和相机内参。 |

[LingxiDrive 读取器](../src/data/lingxidrive.py)默认选择 4 路相机，[LingxiPlanner 读取器](../src/data/lingxiplanner.py)默认选择 6 路。可通过 `training.cameras` 选取部分相机。配置加载器会拒绝未知字段、重复字段、相机名称冲突和类型错误，只加载显式注册的 Python 类。

## 原始数据格式

| 数据项 | LingxiDrive | LingxiPlanner |
|---|---|---|
| 相机标定 | `Map/calib.json` | `calib.json` |
| 自车位姿 | `Map/pose.json` | `map/pose.json` |
| 原始帧目录 | `Data/<index>/` | `data/<frame_ms>/` |
| 帧时间戳 | `frame_meta.json` 中的 `timestamp` 字段 | 帧目录名 |
| 图像时间戳 | 从 `available_sensors` 查到文件名，再以文件名为键查询 `sensor_timestamps` | 文件名 `<source>_<sensor_ms>.jpg` 中最后一个下划线后的数字 |
| 目标检测（OD）标注文件 | `gt_info/Od/<index>.json` | `gt_info/od/auto_label/latest/<frame_ms>.json` |
| OD 时间对齐依据 | 该帧索引对应的前视相机时间戳 | 帧目录名中的时间戳 |

### 时间戳与几何信息

- 帧字段 `index` 表示截取帧范围前的原始序号，`source_key` 保留完整的原始目录名。若所选范围内的 LingxiDrive 帧索引不连续，读取器会发出警告。LingxiPlanner 用时间戳命名目录，相邻帧的目录名可以相差数十毫秒甚至更长。
- 原始帧时间和图像时间以毫秒为单位，位姿时间以秒为单位。读取器统一换算为整数微秒，并分别保留各自的时间戳。时间偏移量按“观测时间减去帧时间”计算。OD 对齐时间戳只用于关联标注与帧，原始数据没有提供独立测得的 OD 时间戳。
- 在 LingxiDrive 中，即使配置只选了侧视相机，读取器仍会从元数据中获取 `TrafficlightSlave4K` 的时间戳以对齐 OD 标注。若有标注但找不到该时间戳，`od_timestamp_us` 保持为 `null`，并发出警告。在 LingxiPlanner 中，同一帧内各相机的采集时间可以不同。
- 读取器检查每路数据的时间戳是否严格递增、位姿时间戳取整后是否重复，以及各项观测时间是否在首末位姿的时间范围内。还需单独查看最大位姿间隔 `max_pose_gap_us`，仅凭首末时间覆盖无法保证插值质量。
- 场景记录保留全部有效的原始位姿，包括所选帧范围前后的位姿。后续导出时会按图像时间采样，因此位姿数量可能不同。位置沿用原始坐标系，四元数按 XYZW 排列。内参矩阵和旋转矩阵按行展开为一维数组。
- 读取器会校验标定参数的维度、数值是否有限、焦距、旋转矩阵的正交性和坐标系的左右手性。图像校正、坐标系变换和位姿插值由后续阶段完成。

### 目标观测与缺失标注

读取器从 `annotations[0].4D_Obj` 读取目标，保留原始类别标签（包括未知类别）和原始包围框向量 `[x, y, z, length, width, height, yaw]`。每个框的原始跟踪 ID 按字符串保存。报告统计这段实录中观测到的框数和去重后的 ID 数。这些计数不能证明标注是真值，也不能据此推算仿真中的动态对象数量。

| 原始标注情况 | 帧字段 `boxes` | 检查报告 |
|---|---|---|
| 明确提供了空数组 | `[]` | 已观测，目标数为 0 |
| 缺少 OD 文件 | `null` | 观测不可用，记录警告 |
| 数组格式错误或同一帧内跟踪 ID 重复 | `null` | 观测不可用，记录错误 |
| 包含有效目标 | 包围框数组 | 已观测，按原始类别标签计数 |

缺失观测时，读取器不会补造目标。例如，仅凭相机图像，读取器无法生成闸杆的动态轨迹。

## 接入新数据格式

1. 选择稳定的适配器名称，在读取器的 `cameras` 属性中定义传感器映射和目标分辨率。
2. 在 `src/data/` 下新增读取器，实现 [BaseDatasetAdapter](../src/data/base.py) 接口。若沿用现有标定和位姿文件布局，设置目录相关属性，说明 `od_time_basis` 并实现 `read_frame` 即可。若存储结构或元数据不同，按需重写数据选择逻辑或 `read_sequence`。将原始格式的解析逻辑集中在该读取器中。
3. 在[适配器注册表](../src/data/__init__.py)的 `_adapters()` 中注册新类，并同步更新 `scenes.schema.json` 中允许的 `dataset` 名称。统一返回 `SceneRecord` 和诊断信息，使命令行入口和检查摘要无需适配具体格式。若修改与现有数据结构不兼容，请更新结构版本号。
4. 扩充[合成测试数据](../tests/fixtures.py)和[适配器测试](../tests/test_datasets.py)，覆盖实录目录发现、帧目录乱序创建、部分帧选取、图像缺失、各路时间戳不同步、可选标注和无效标定等情况。运行完整测试集，并选取一段已知的真实录制数据进行检查。

### 调用 Python 接口

```python
from alpasim_pipeline.config.data import load_config
from alpasim_pipeline.data import create_adapter
from alpasim_pipeline.data.inspection import summarize

config = load_config("configs/config.yaml", dataset="lingxidrive", root="/data/LingxiDrive")
reader = create_adapter(config)
scene = reader.read_sequence("0000540.clip")
report = summarize(scene)
print(report["status"], report["errors"], report["warnings"])
```

使用[命令行入口](../src/cli.py)检查数据时，程序会在原始数据根目录之外新建输出目录，先写入场景记录，再写入检查摘要。请等命令执行完毕，并确认摘要文件已生成后再使用输出结果。
