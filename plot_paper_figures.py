"""Plot the saved Figure 8 curves and M1/M2 allocation profiles."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import tempfile

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "spgg_matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

PACKAGE_DIR = Path(__file__).resolve().parent
POLICY_LABELS = {
    "agent": "RL-Agent", "m1": "M1", "m2": "M2",
    "proportional": "Proportional", "equal": "Equal",
    "interpolation": "Interpolation",
}
POLICY_ALIASES = {
    "gnn": "agent", "rl-agent": "agent", "rl": "agent",
    "prop": "proportional", "uniform": "equal",
    "adaptive": "interpolation", "pool-power-mix": "interpolation",
}
TOPOLOGY_LABELS = {
    "regular": "Regular",
    "scale_free": "BA",
    "erdos_renyi": "ER",
    "small_world": "WS",
}
POLICY_ORDER = ("m1", "m2", "proportional", "equal", "interpolation", "agent")
POLICY_STYLES = {
    "agent": {"color": "#E3A008", "linestyle": "-", "zorder": 3},
    "m1": {"color": "#2E8B57", "linestyle": "-.", "zorder": 4},
    "m2": {"color": "#BD93DA", "linestyle": "--", "zorder": 5},
    "proportional": {"color": "#1E4688", "linestyle": ":", "zorder": 3},
    "equal": {"color": "#E56051", "linestyle": (0, (5, 2)), "zorder": 3},
    "interpolation": {"color": "#008B8B", "linestyle": "-", "zorder": 1},
}
METRICS = (
    ("cooperation_rate_mean", "Cooperation rate", r"$f_c$"),
    ("mean_resource_mean", "Mean resource", r"$\bar{R}(t)$"),
    ("resource_gini_mean", "Resource inequality", "Gini"),
)
COMPONENTS = (
    ("weight_unit_investment", "Proportional", "#1E468B"),
    ("weight_equal", "Equal", "#E56051"),
    ("weight_self", "Self", "#9467BC"),
)


def canonical_policy_name(name: str) -> str:
    """Normalize the labels stored in the saved plotting tables."""
    normalized = str(name).strip().lower().replace("_", "-")
    normalized = POLICY_ALIASES.get(normalized, normalized)
    if normalized not in POLICY_LABELS:
        raise ValueError(f"Unknown policy label in plot data: {name!r}")
    return normalized


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} contains no data rows.")
    return rows


def _values(rows: list[dict[str, str]], column: str) -> np.ndarray:
    values = np.asarray([float(row[column]) for row in rows], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Column {column!r} contains non-finite values.")
    return values


def _read_dynamics_series(path: Path) -> tuple[dict, set[int]]:
    """Read every plotted point while keeping only the needed numeric columns."""
    required = {"policy", "step", "topology", *(metric[0] for metric in METRICS)}
    grouped, counts = {}, set()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            key = (row["topology"], canonical_policy_name(row["policy"]))
            series = grouped.setdefault(key, {"step": [], **{metric[0]: [] for metric in METRICS}})
            series["step"].append(int(row["step"]))
            for metric, _, _ in METRICS:
                series[metric].append(float(row[metric]))
            if row.get("count_episodes"):
                counts.add(int(row["count_episodes"]))
    if not grouped:
        raise ValueError(f"{path} contains no data rows.")
    for series in grouped.values():
        steps = np.asarray(series["step"], dtype=np.int64)
        order = np.argsort(steps, kind="stable")
        series["step"] = steps[order]
        for metric, _, _ in METRICS:
            values = np.asarray(series[metric], dtype=np.float64)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Column {metric!r} contains non-finite values.")
            series[metric] = values[order]
    return grouped, counts


def plot_dynamics(data_dir: Path) -> Figure:
    """Plot the saved values without smoothing, resampling or simulation."""
    path = data_dir / "published_dynamics/policy_rollout_step_metrics.csv.gz"
    grouped, counts = _read_dynamics_series(path)

    figure, axes = plt.subplots(4, 3, figsize=(13.5, 12), sharex=True)
    for row_index, (topology, topology_label) in enumerate(TOPOLOGY_LABELS.items()):
        for col_index, (metric, title, ylabel) in enumerate(METRICS):
            axis = axes[row_index, col_index]
            for policy in POLICY_ORDER:
                series = grouped.get((topology, policy))
                if series is None:
                    raise ValueError(f"{path} has no {topology}/{policy} series.")
                axis.plot(
                    series["step"],
                    series[metric],
                    label=POLICY_LABELS[policy],
                    linewidth=2.1 if policy == "agent" else 1.7,
                    **POLICY_STYLES[policy],
                )
            axis.set_xscale("symlog", linthresh=1)
            axis.set_xlim(left=0)
            axis.grid(axis="y", linewidth=0.5, alpha=0.25)
            axis.set_ylabel(f"{topology_label}\n{ylabel}" if col_index == 0 else ylabel)
            if row_index == 0:
                axis.set_title(title)
            if row_index == 3:
                axis.set_xlabel("Step")
            axis.tick_params(labelsize=9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=6, frameon=False)
    updates = max(int(series["step"][-1]) for series in grouped.values())
    scale = f"{updates + 1:,} steps"
    if len(counts) == 1:
        scale += f", mean of {next(iter(counts))} runs per policy/topology"
    figure.suptitle(f"Saved long-run dynamics: {scale}", y=0.995, fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.3)
    return figure


def plot_m1(data_dir: Path) -> Figure:
    """Draw saved M1 bin references and piecewise weights."""
    path = data_dir / "m1_resource_conditioned" / "binned_unitinv_equal_profile.csv"
    rows = _read_csv(path, {"row_kind", "ego_resource_x", *(item[0] for item in COMPONENTS)})
    references = sorted((row for row in rows if row["row_kind"] == "reference_bin"),
                        key=lambda row: float(row["ego_resource_x"]))
    if not references:
        raise ValueError(f"{path} needs reference_bin rows.")
    with (data_dir / "m1_resource_conditioned/binned_unitinv_equal_profile_summary.json").open(encoding="utf-8") as handle:
        profile = json.load(handle)["policy_summary"]
    edges = np.asarray(profile["bin_edges_resource"], dtype=np.float64)
    weights = np.asarray(profile["bin_weight_rows"], dtype=np.float64)
    if (edges.ndim != 1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0)
            or weights.shape != (len(edges) - 1, len(COMPONENTS))
            or not np.all(np.isfinite(weights)) or np.any(weights < 0)):
        raise ValueError("M1 profile resource edges and mixture rows are invalid.")
    sums = weights.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("M1 mixture weights must have positive row sums.")
    weights = weights / sums

    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    for component, (column, label, color) in enumerate(COMPONENTS):
        # The final reference center uses its saved cap-transformed resource,
        # as in the original M1 plot, rather than the uncapped resource mean.
        axis.scatter(_values(references, "ego_resource_x"), _values(references, column),
                     facecolors="none", edgecolors=color, s=35, linewidths=1,
                     alpha=0.55, zorder=2)
        axis.stairs(weights[:, component], edges, baseline=None, label=label,
                    color=color, linewidth=2, zorder=3)
    axis.set_xlabel(r"$\bar{R}_{ego}(t)$")
    axis.set_ylabel("Mixture weight")
    axis.set_xlim(float(edges[0]), float(edges[-1]))
    axis.set_ylim(-0.02, 1.02)
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.grid(axis="y", linewidth=0.6, alpha=0.3)
    axis.legend(ncol=3, frameon=False)
    axis.set_title("M1 resource-conditioned allocation")
    figure.tight_layout()
    return figure


def plot_m2(data_dir: Path) -> Figure:
    """Draw saved resource bins and fitting references for four degree groups."""
    path = data_dir / "m2_degree_conditioned" / "degree_conditioned_profile.csv"
    rows = _read_csv(
        path,
        {"row_kind", "ego_mean_resource", "sender_degree_bin", "sender_degree_bin_index", *(item[0] for item in COMPONENTS)},
    )
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(int(row["sender_degree_bin_index"]), []).append(row)
    if len(grouped) != 4:
        raise ValueError(f"{path} must contain four sender-degree groups.")
    with (data_dir / "m2_degree_conditioned/degree_conditioned_profile_summary.json").open(encoding="utf-8") as handle:
        parameters = json.load(handle)

    figure, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for axis, group in zip(axes, (grouped[index] for index in sorted(grouped))):
        references = sorted(
            (row for row in group if row["row_kind"] == "reference_bin"),
            key=lambda row: float(row["ego_mean_resource"]),
        )
        if not references:
            raise ValueError(f"{path}: each group needs reference_bin rows.")
        profile = parameters["bin_profiles"][group[0]["sender_degree_bin"]]
        edges = np.asarray(profile["bin_edges_resource"], dtype=np.float64)
        weights = np.clip(np.asarray(profile["bin_weight_rows"], dtype=np.float64), 0, None)
        if weights.shape != (len(edges) - 1, len(COMPONENTS)) or np.any(np.diff(edges) <= 0):
            raise ValueError("M2 profile resource edges and mixture rows do not agree.")
        sums = weights.sum(axis=1, keepdims=True)
        if np.any(sums <= 0) or not np.all(np.isfinite(weights)):
            raise ValueError("M2 profile contains invalid mixture weights.")
        weights = weights / sums
        # Extend the first/last fitted bin to the saved plotting domain.
        # Keep every real internal boundary, including narrow bins.
        domain_right = float(profile["tail_cap_resource"])
        plot_edges = np.unique(np.concatenate(([0.0], edges[(edges > 0) & (edges < domain_right)], [domain_right])))
        midpoints = (plot_edges[:-1] + plot_edges[1:]) / 2
        indices = np.clip(np.searchsorted(edges, midpoints, side="right") - 1, 0, len(weights) - 1)
        for component, (column, label, color) in enumerate(COMPONENTS):
            axis.scatter(
                _values(references, "ego_mean_resource"),
                _values(references, column),
                marker="o",
                s=34,
                facecolors="none",
                edgecolors=color,
                linewidths=1,
                alpha=0.45,
                zorder=2,
            )
            axis.stairs(
                weights[indices, component],
                plot_edges,
                baseline=None,
                label=label,
                color=color,
                linewidth=2,
                zorder=3,
            )
        axis.set_title(group[0]["sender_degree_bin"])
        axis.set_xlabel(r"$\bar{R}_{ego}(t)$")
        axis.set_xlim(0, domain_right)
        axis.set_ylim(-0.02, 1.02)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.grid(axis="y", linewidth=0.6, alpha=0.3)
        axis.tick_params(labelsize=9)
    axes[0].set_ylabel("Mixture weight")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3, frameon=False)
    figure.suptitle("M2 degree-conditioned allocation profiles", y=0.995, fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.80))
    return figure


def _save_figure(figure: Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        path = output_dir / f"{stem}.{extension}"
        figure.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("all", "published-dynamics", "m1", "m2"), default="all",
                        help="Plot all three saved figure sets by default.")
    parser.add_argument("--data-dir", type=Path, default=PACKAGE_DIR / "paper_data")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_DIR / "results" / "paper_figures")
    args = parser.parse_args()
    if args.figure in ("all", "published-dynamics"):
        _save_figure(plot_dynamics(args.data_dir), args.output_dir, "published_six_policy_dynamics")
    if args.figure in ("all", "m1"):
        _save_figure(plot_m1(args.data_dir), args.output_dir, "m1_resource_profile")
    if args.figure in ("all", "m2"):
        _save_figure(plot_m2(args.data_dir), args.output_dir, "degree_conditioned_profile_publication")


if __name__ == "__main__":
    main()
