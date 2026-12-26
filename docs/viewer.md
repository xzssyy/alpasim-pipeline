# 场景检查器与 SSH 端口转发

在浏览器中查看 USDZ 场景的各路相机画面、图像清晰度和目标轨迹。服务器需要配备 GPU 并安装 AlpaSim 和 NuRec。

## 在服务器启动检查器

在仓库根目录[激活环境](installation.md#复用已有依赖)，指定要查看的场景。

```bash
alpasim-pipeline viewer --usdz runs/drive-0001504/scene.usdz --port 8080
```

AlpaSim 会输出场景 ID、各相机帧数和交通参与者数量。保持终端开启，等待 NuRec 加载场景并启动 Viser。

## 在本机转发端口

打开本机终端，将 `my-server` 换成 SSH 别名或 `user@host`。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 my-server
```

在本机浏览器打开 [http://127.0.0.1:18080/](http://127.0.0.1:18080/)。如果直接使用服务器上的浏览器，访问 [http://127.0.0.1:8080/](http://127.0.0.1:8080/)。

| 常见问题 | 处理方法 |
|---|---|
| SSH 使用自定义端口 | 在 `my-server` 前加上 `-p PORT`。 |
| 本机端口 `18080` 已占用 | 同时修改 SSH 命令和浏览器地址中的 `18080`。 |
| 服务器端口 `8080` 已占用 | 同时修改检查器的 `--port` 和 SSH 命令中的最后一个端口号。 |
| 已连接但没有画面 | 查看服务器日志，等待相机面板和首帧加载完成。 |

## 查看场景

- 在 `Choose camera trajectory` 中选择相机，拖动 `Time offset (us)` 查看不同时刻的画面。
- 移动视角时，检查器会将画面的宽和高各减半。停止移动后，等画面恢复原始分辨率再判断清晰度。
- 在 `Pinhole controls` 中，使用 `Toggle camera frusta overlay` 隐藏相机视锥，使用 `Toggle bbox overlay` 显示或隐藏包围框。
- 启动时加上 `--full-overlays` 可显示高斯中心和自车模型。开启这些图层会增加传输量，渲染分辨率保持不变。

## 关闭检查器

在服务器终端按 `Ctrl+C` 停止渲染并释放 GPU，在本机 SSH 终端按 `Ctrl+C` 关闭隧道。只关闭浏览器标签页时，服务器仍会继续运行。
