# SPGG paper data and plotting

[中文](README.md)

Saved Figure 8 curves, M1/M2 resource-bin weights and reference data, with scripts that render PNG/PDF figures from these files.

With Python 3.10+, run from this directory:

```bash
python -m pip install -r requirements.txt
python plot_paper_figures.py --figure all
```

Select one figure with `published-dynamics`, `m1` or `m2`. Output: `results/paper_figures/`.

Quick start: `run.bat --install` on Windows or `bash run.sh --install` on Linux/macOS. Omit `--install` on later runs.

With Docker Desktop using Linux containers:

```bash
docker compose up --build
```

Results are saved to the host `results/` folder. Select one figure with `docker compose run --rm spgg --figure m1`.

Data: `paper_data/`. Saved figures: `paper_figures/`. The Figure 8 source table records a mean of 10 runs per curve. Sources and checksums: [manifest.json](paper_data/manifest.json).
