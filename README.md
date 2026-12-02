# SPGG 论文数据与绘图

[English](README_EN.md)

包含论文 Fig. 8 的保存曲线数据、M1/M2 分箱权重与参考数据，以及读取这些数据生成 PNG/PDF 的绘图脚本。

Python 3.10+，在本目录执行：

```bash
python -m pip install -r requirements.txt
python plot_paper_figures.py --figure all
```

单独绘图可选：`published-dynamics`、`m1`、`m2`。图片输出到 `results/paper_figures/`。

Windows 一键执行 `run.bat --install`；Linux/macOS 执行 `bash run.sh --install`。后续可省略 `--install`。

使用 Docker Desktop（Linux 容器）：

```bash
docker compose up --build
```

结果同样保存在本机 `results/`。单独绘图示例：`docker compose run --rm spgg --figure m1`。

数据见 `paper_data/`，保存图件见 `paper_figures/`。Fig. 8 源表记录每条曲线平均 10 次运行，数据说明与校验值见 [manifest.json](paper_data/manifest.json)。
