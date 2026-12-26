# AlpaSim Pipeline

将 LingxiDrive 和 LingxiPlanner 实录重建为 USDZ 场景，用于 AlpaSim 回放、场景检查和 Alpamayo 2 闭环测试。

[运行配置](configs/config.yaml) · [场景清单示例](examples/scenes.json) · [数据格式](docs/datasets.md) · [质量评估](docs/validation.md#可选的重建质量评估) · [故障排查](docs/validation.md#故障排查与重试)

## 安装与环境检查

[详细说明 · 安装依赖、复用环境与检查路径](docs/installation.md)

在 Linux x86_64 服务器的仓库根目录执行。训练和渲染需要 NVIDIA GPU 和 CUDA。

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/.envs/alpasim_pipeline_environment"
uv sync --locked --python 3.12 --extra cpu
source "$UV_PROJECT_ENVIRONMENT/bin/activate"

export DEPS="$PWD/deps"
python tool/install_alpasim.py --deps "$DEPS"      # 仿真与闭环评测
python tool/install_nurec.py --deps "$DEPS"        # 场景训练与渲染
python tool/install_segmentation.py --deps "$DEPS" # 语义分割，仅动态重建需要
alpasim-pipeline check-env
```

## 一键生成 USDZ

[数据准备与分步操作](docs/usdz.md) · [训练配方与参数](docs/training.md) · [检查生成结果](docs/usdz.md#检查结果)

默认使用动态 Car2Sim，训练 30,000 步。替换数据根目录，每次使用新的输出目录。

```bash
export LINGXIDRIVE_ROOT=/data/LingxiDrive

alpasim-pipeline run --until usdz --background --recipe car2sim_lidarfree \
  --dataset lingxidrive --root "$LINGXIDRIVE_ROOT/0001504.clip" \
  --output runs/drive-0001504
```

等 `runs/drive-0001504/status.json` 显示 `complete` 后，即可使用同目录的 `scene.usdz`。

## 断点恢复与追加训练

[检查点保存间隔](docs/training.md#检查点保存间隔) · [恢复与追加训练规则](docs/training.md#断点恢复与追加训练)

默认仅在训练结束时保存。需要中途恢复时，训练前将对应配方的 `advanced.checkpoint_interval` 设为正整数。

```bash
# 从已保存的检查点恢复
alpasim-pipeline resume --run runs/drive-0001504 --background

# 追加训练至累计 40,000 步
alpasim-pipeline resume --run runs/drive-0001504 --iterations 40000 --background
```

## 场景检查器

[详细说明 · SSH 转发、高清预览与端口排查](docs/viewer.md)

```bash
# 服务器启动高清查看器
alpasim-pipeline viewer --usdz runs/drive-0001504/scene.usdz --port 8080

# 本机开启 SSH 转发，将 my-server 替换为服务器别名
ssh -N -L 127.0.0.1:18080:127.0.0.1:8080 my-server
```

在本机浏览器打开 [场景检查器](http://127.0.0.1:18080/)。

<a id="闭环模拟"></a>

## 接入 Alpamayo 2 闭环

[详细说明 · Edge 和 Super 接入、导航指令与结果检查](docs/closed-loop.md)

按[模型路径说明](docs/closed-loop.md#设置模型路径)设置已有模型的环境变量。

```bash
MODEL=edge  # edge 或 super
SCENE=runs/drive-0001504/scene.usdz
alpasim-pipeline check-env --model "$MODEL"
alpasim-pipeline closed-loop --usdz "$SCENE" --model "$MODEL" \
  --navigation "Continue straight. Stay in your current lane." --output "runs/$MODEL-straight"
```

Edge 闭环视频保存在 `runs/edge-straight/front.mp4`。
