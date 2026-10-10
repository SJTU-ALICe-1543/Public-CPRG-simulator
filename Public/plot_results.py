"""Plot cooperation, resources and Gini from simulate.py's CSV output."""

import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from .policies import POLICY_LABELS
else:
    from policies import POLICY_LABELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Output image (default: results_dir/dynamics.png).")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (args.results_dir / "trajectories.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        parser.error("trajectories.csv contains no simulation rows.")
    topologies = list(dict.fromkeys(row["topology"] for row in rows))
    groups = {}
    for row in rows:
        key = (row["topology"], row["policy"], int(row["step"]))
        totals, count = groups.get(key, (np.zeros(3), 0))
        groups[key] = (totals + [float(row[name]) for name in ("cooperation_rate", "mean_resource", "gini")], count + 1)
    figure, axes = plt.subplots(3, len(topologies), figsize=(5 * len(topologies), 9), squeeze=False, sharex="col")
    metrics = (("cooperation_rate", "Cooperation rate"), ("mean_resource", "Mean resource"), ("gini", "Resource Gini"))
    for column, topology in enumerate(topologies):
        selected = [row for row in rows if row["topology"] == topology]
        policies = list(dict.fromkeys(row["policy"] for row in selected))
        for policy in policies:
            policy_rows = [row for row in selected if row["policy"] == policy]
            steps = sorted({int(row["step"]) for row in policy_rows})
            for index, (metric, label) in enumerate(metrics):
                values = [groups[topology, policy, step][0][index] / groups[topology, policy, step][1] for step in steps]
                axes[index, column].plot(steps, values, label=POLICY_LABELS[policy], linewidth=1.7)
                axes[index, column].set_ylabel(label)
                axes[index, column].grid(alpha=0.2)
        axes[0, column].set_title(topology)
        axes[2, column].set_xlabel("Environment updates")
        axes[0, column].legend(fontsize=8)
    figure.tight_layout()
    output = args.output or args.results_dir / "dynamics.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(f"Saved plot to {output}")


if __name__ == "__main__":
    main()
