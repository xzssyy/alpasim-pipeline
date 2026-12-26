# 安装与环境检查

在 Linux x86_64 服务器的仓库根目录执行以下命令。已安装的组件可以[复用已有依赖](#复用已有依赖)。动态 Car2Sim 还需要 SegFormer-B0。

## 安装本项目

请先安装 `uv`、Git、C/C++ 编译工具链、Rust 和 Cargo、tar、Skopeo。训练和渲染还需要 NVIDIA 驱动和 CUDA。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.envs/alpasim_pipeline_environment"
uv sync --locked --python 3.12 --extra cpu
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
alpasim-pipeline --help
```

[pyproject.toml](../pyproject.toml) 定义依赖，[uv.lock](../uv.lock) 锁定版本。`cpu` 可选依赖包含图像校正、三角化和视频处理所需的库。

### 复用镜像缓存（可选）

如果服务器已缓存依赖，但离线执行 `uv sync` 仍提示找不到软件包，先检查 `UV_CACHE_DIR` 和 `UV_DEFAULT_INDEX`。同一个包在不同索引下使用不同缓存。仓库的锁文件以 PyPI 为源，下面以清华镜像缓存为例，从锁文件导出固定版本及哈希，不修改 `uv.lock`。

先确认 Python 3.12、构建工具及所需的包均已缓存，并将 `UV_CACHE_DIR` 指向已有缓存。以下命令在仓库根目录执行，使用新的项目环境目录。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.envs/alpasim_pipeline_environment"
MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple
(
  set -e
  unset UV_DEFAULT_INDEX
  if [ ! -e "$UV_PROJECT_ENVIRONMENT" ]; then
    uv venv --offline --python 3.12 "$UV_PROJECT_ENVIRONMENT"
  fi
  PY="$UV_PROJECT_ENVIRONMENT/bin/python"
  LOCKED="$UV_PROJECT_ENVIRONMENT/cpu-locked.txt"
  uv export --offline --locked --no-dev --extra cpu --no-emit-project -o "$LOCKED"
  uv pip install --offline --python "$PY" --default-index "$MIRROR" --require-hashes -r "$LOCKED"
  uv pip install --offline --python "$PY" --no-deps -e .
  uv pip check --python "$PY"
  uv sync --offline --locked --python 3.12 --extra cpu --check
)
```

确认最后一条命令提示 `Would make no changes` 后，执行 `source "$UV_PROJECT_ENVIRONMENT/bin/activate"`。如果缓存不完整，先在可联网的环境中补齐依赖。不要手动修改锁文件中的版本或哈希。

## 安装外部依赖

```bash
export DEPS="$PWD/deps"
python tool/install_alpasim.py --deps "$DEPS"
python tool/install_nurec.py --deps "$DEPS"
python tool/install_segmentation.py --deps "$DEPS"
```

| 安装脚本 | 作用 | 默认位置 |
|---|---|---|
| [AlpaSim](../tool/install_alpasim.py) | 下载 v2026.12，在独立环境安装 USDZ 读取器、闭环服务和 Driver 入口。 | `deps/alpasim`、`deps/envs/alpasim` |
| [NuRec](../tool/install_nurec.py) | 下载并校验镜像层，解包训练和渲染环境，无需启动 Docker。 | `deps/nurec/26.10.00` |
| [SegFormer](../tool/install_segmentation.py) | 安装分割环境，下载模型并在 CPU 上验证。静态重建可跳过。 | `deps/segmentation`、`deps/models/segformer-b0` |

如需复用已下载的 NuRec 镜像层，在安装命令后加上 `--image-dir /path/to/image`。该目录需要包含 `manifest.json` 及其对应的镜像层。AlpaSim 安装脚本会检查已有环境并保留其中的依赖。

## 复用已有依赖

[项目配置](../configs/config.yaml) 根据 `DEPS` 确定默认路径。打开新终端后，在仓库根目录执行以下命令。

```bash
source "$PWD/.envs/alpasim_pipeline_environment/bin/activate"
export DEPS="$PWD/deps"
```

只需为与默认位置不同的依赖设置环境变量，路径请使用绝对路径。

| 环境变量 | 对应路径 |
|---|---|
| `LINGXI_ALPASIM_ROOT` | 包含 `src/` 的 AlpaSim 源码根目录 |
| `LINGXI_ALPASIM_PYTHON` | 完整 AlpaSim 环境中的 `bin/python` |
| `LINGXI_NUREC_ROOT` | 包含 `app/run` 的 NuRec 解包目录 |
| `LINGXI_NUREC_PYTHON` | 可选，用于替换 NuRec 自带的 Python 解释器 |
| `LINGXI_SEGMENTATION_PYTHON` | 分割环境中的 `bin/python` |
| `LINGXI_SEGMENTATION_WEIGHTS` | SegFormer-B0 本地权重目录 |
| `LINGXI_ENV_SCRIPT` | 可选，供子进程加载的可信环境初始化脚本 |
| `LINGXI_CACHE` | 可写的运行缓存目录 |

## 检查安装

```bash
alpasim-pipeline check-env
```

确认本机配置、AlpaSim 和 NuRec 三项检查均显示 `[PASS]`。检查器在 CPU 上运行，GPU 渲染和分割权重需另行验证。若缺少组件，请核对提示中的路径和对应安装脚本的输出。

接下来可以[生成 USDZ](usdz.md) 或[查看已有场景](viewer.md)。
