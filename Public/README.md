# Public SPGG simulator

Includes the SPGG environment, a pretrained RL-Agent, and M1, M2, Proportional, Equal and Interpolation policies for inference, short simulations and plotting saved data.

Docker: start Docker Desktop with Linux containers on Windows, then run from `Public/`:

```bash
docker compose up --build
docker compose run --rm spgg --policy m2 --topology ba --steps 10
```

The default runs six policies on four topologies for five steps. Results are saved to the host `results/` folder. Plot saved M1 data with `docker compose run --rm --entrypoint python spgg plot_paper_figures.py --figure m1`.

For Python 3.10+, run from `Public/`:

Quick start: `bash run.sh --install` on Linux, macOS or Git Bash; `run.bat --install` on Windows. Omit `--install` on later runs. The default runs all six policies on four topologies for five steps.

```bash
python -m pip install -r requirements.txt -r requirements-plot.txt
python simulate.py --policy all --steps 5
python simulate.py --policy m2 --topology ba --steps 10
python plot_paper_figures.py --figure published-dynamics
python plot_paper_figures.py --figure m1
```

Policies: `agent`, `m1`, `m2`, `proportional`, `equal`, `interpolation`, `all`.
Topologies: `regular`, `ba`, `er`, `ws`, `all`.

Defaults: CPU, 50 nodes. Settings: [environment.json](environment.json). Simulations save data to `results/` without plotting.
Interpolation uses raw pools and local theoretical capacities, with exponent `k=13`.

Each saved Figure 8 curve is the mean of 50 runs. The M1 mechanism plot uses saved resource-bin weights and reference points. Independent simulations differ numerically from the original figure and are not claimed to reproduce the full same published experiments.
