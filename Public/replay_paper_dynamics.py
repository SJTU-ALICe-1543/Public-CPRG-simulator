"""Run the six public allocation mechanisms on reproducible SPGG graphs.

Every metric uses the current observation: step 0 is the initial state and step
T is the state after T updates. The bundled 200-update, two-run dataset is a
short demonstration newly computed with the current public allocation rules.
No training or parameter fitting occurs.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from typing import Mapping

import numpy as np

if __package__:
    from .policies import POLICY_LABELS, canonical_policy_name, load_policy
    from .simulate import TOPOLOGIES, build_environment, load_config
else:
    from policies import POLICY_LABELS, canonical_policy_name, load_policy
    from simulate import TOPOLOGIES, build_environment, load_config

ROOT = Path(__file__).resolve().parent
SOURCE_POLICIES = ("m1", "m2", "proportional", "equal", "interpolation", "agent")
TOPOLOGY_LABELS = {"regular": "Regular", "scale_free": "BA", "erdos_renyi": "ER", "small_world": "WS"}
METRICS = (
    "preceding_transition_reward_mean", "cooperation_rate_mean", "resource_gini_mean",
    "mean_resource_mean", "mean_pool_grown_mean", "mean_self_allocation_mean", "offer_gini_mean",
)
SOURCE_IDENTITY = "regenerated_public_simulation"


def _offer_gini(values: np.ndarray) -> float:
    values = np.clip(np.asarray(values, dtype=np.float64), 0, None)
    total = float(values.sum())
    if total <= 1e-12:
        return 0.0
    return float(np.abs(values[:, None] - values[None, :]).sum() / (2 * len(values) * total))


def load_replay_policy(name: str, *, device: str = "cpu"):
    """Load the same public allocation policy used by the short-run CLI."""
    return load_policy(name, device=device)


def _episode_seed(record: dict, fallback: int) -> int:
    value = record.get("episode_seed")
    return int(fallback if value is None or value == "" else value)


def reference_metadata(config: dict, saved: list[dict], *, episodes: int, topologies: tuple[str, ...]) -> list[dict]:
    """Keep the first two reference seeds and independently seed further runs."""
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    known = {(row["topology"], int(row["episode"])): row for row in saved}
    records = []
    for topology in topologies:
        topology_index = tuple(TOPOLOGY_LABELS).index(topology)
        for episode in range(episodes):
            if episode < 2 and (topology, episode) in known:
                source = known[topology, episode]
                graph_seed = int(source["graph_seed"])
                seed = _episode_seed(source, int(config["seed"]) + episode)
            else:
                graph_sequence, state_sequence = np.random.SeedSequence(
                    [int(config["seed"]), topology_index, episode]
                ).spawn(2)
                graph_seed = int(graph_sequence.generate_state(1, dtype=np.uint32)[0])
                seed = int(state_sequence.generate_state(1, dtype=np.uint64)[0])
            records.append({
                "topology": topology, "episode": episode,
                "graph_seed": graph_seed, "episode_seed": seed,
            })
    return records


def run_episode(env, policy, *, seed: int, steps: int) -> tuple[list[dict], dict]:
    """Record one initial state and one state after each environment update."""
    if steps <= 0:
        raise ValueError("steps must be positive.")
    observation = env.reset(seed=seed)
    rows, total_reward = [], 0.0
    preceding_reward = 0.0
    for step in range(steps + 1):
        allocation = np.asarray(policy.allocate(observation), dtype=np.float64)
        mask = observation["local_mask"]
        grown = observation["pool_grown"]
        if allocation.shape != mask.shape or not np.all(np.isfinite(allocation)):
            raise RuntimeError("Policy returned an invalid allocation matrix.")
        if np.any(allocation < 0) or np.any(allocation[~mask]) or not np.allclose(allocation.sum(axis=1), 1, atol=1e-6):
            raise RuntimeError("Allocation must be non-negative, local and row-normalized.")
        row = {
            "step": step,
            "preceding_transition_reward_mean": float(preceding_reward),
            "cooperation_rate_mean": float(np.mean(observation["x_actual"])),
            "resource_gini_mean": float(np.asarray(observation["gini"]).item()),
            "mean_resource_mean": float(np.mean(observation["resources"])),
            "mean_pool_grown_mean": float(np.mean(grown)),
            "mean_self_allocation_mean": float(np.mean(np.diag(allocation))),
            "offer_gini_mean": float(np.mean([
                _offer_gini(grown[i] * allocation[i, mask[i]]) for i in range(env.num_nodes)
            ])),
        }
        if not all(np.isfinite(row[key]) for key in METRICS):
            raise RuntimeError("Non-finite simulation metric encountered.")
        rows.append(row)
        if step == steps:
            break
        observation, preceding_reward, done, _ = env.step(allocation)
        if done != (step + 1 == steps):
            raise RuntimeError("Environment termination does not match the requested updates.")
        total_reward += preceding_reward
    return rows, {
        "steps": steps, "total_reward": float(total_reward),
        "mean_reward": float(total_reward / steps),
        "final_cooperation_rate": rows[-1]["cooperation_rate_mean"],
        "final_gini": rows[-1]["resource_gini_mean"],
        "final_mean_resource": rows[-1]["mean_resource_mean"],
    }


def run_reference_simulations(
    config: dict, metadata: list[dict], policies: Mapping[str, object], *, steps: int,
) -> tuple[dict[str, list[dict]], dict]:
    """Run paired policies on the supplied fixed graphs and reset seeds."""
    if not policies or not metadata:
        raise ValueError("At least one policy and one graph are required.")
    step_rows, episode_rows, graph_rows, summary_rows, environments = [], [], [], [], []
    topologies = tuple(dict.fromkeys(row["topology"] for row in metadata))
    for topology in topologies:
        graphs = [row for row in metadata if row["topology"] == topology]
        sums = {name: np.zeros((steps + 1, len(METRICS)), dtype=np.float64) for name in policies}
        for graph in graphs:
            episode = int(graph["episode"])
            seed = _episode_seed(graph, int(config["seed"]) + episode)
            env, graph_seed = build_environment(
                config, topology=topology, graph_index=episode,
                graph_seed=int(graph["graph_seed"]), steps=steps,
            )
            graph_rows.append({
                "topology": topology, "topology_label": TOPOLOGY_LABELS[topology],
                "episode": episode, "graph_seed": graph_seed, "episode_seed": seed,
                "graph_num_nodes": env.num_nodes,
                "regular_degree": config["network"]["regular_degree"],
                "er_target_mean_degree": config["network"]["er_target_mean_degree"],
                "ws_degree": config["network"]["ws_degree"],
                "ws_rewiring_prob": config["network"]["ws_rewiring_prob"],
                "ba_attachments_per_new_node": config["network"]["ba_attachments_per_new_node"],
            })
            environments.append({
                "topology": topology, "episode": episode, "graph_seed": graph_seed,
                "episode_seed": seed, "environment": asdict(env.config),
            })
            for name, policy in policies.items():
                rows, final = run_episode(env, policy, seed=seed, steps=steps)
                sums[name] += np.asarray([[row[key] for key in METRICS] for row in rows], dtype=np.float64)
                episode_rows.append({
                    "policy": name, "topology": topology, "topology_label": TOPOLOGY_LABELS[topology],
                    "episode": episode, "graph_seed": graph_seed, "episode_seed": seed, **final,
                })
        for name in policies:
            means = sums[name] / len(graphs)
            for step in range(steps + 1):
                step_rows.append({
                    "policy": name, "step": step, "count_episodes": len(graphs),
                    **{key: float(means[step, index]) for index, key in enumerate(METRICS)},
                    "topology": topology, "topology_label": TOPOLOGY_LABELS[topology],
                })
            finals = [row for row in episode_rows if row["topology"] == topology and row["policy"] == name]
            summary_rows.append({
                "topology": topology, "topology_label": TOPOLOGY_LABELS[topology],
                "policy": name, "policy_label": POLICY_LABELS[canonical_policy_name(name)],
                "episodes": len(graphs),
                "return_mean": float(np.mean([row["total_reward"] for row in finals])),
                "reward_per_step_mean": float(np.mean([row["mean_reward"] for row in finals])),
                "final_cooperation_mean": float(np.mean([row["final_cooperation_rate"] for row in finals])),
                "final_gini_mean": float(np.mean([row["final_gini"] for row in finals])),
                "final_mean_resource_mean": float(np.mean([row["final_mean_resource"] for row in finals])),
                "mean_self_allocation_mean": float(np.mean(means[:, METRICS.index("mean_self_allocation_mean")])),
            })
        print(f"{topology}: {len(graphs)} graphs x {len(policies)} policies x {steps} updates", flush=True)
    datasets = {
        "policy_rollout_step_metrics.csv": step_rows,
        "episode_summary.csv": episode_rows,
        "episode_graph_metadata.csv": graph_rows,
        "topology_summary.csv": summary_rows,
    }
    record = {
        "source_identity": SOURCE_IDENTITY,
        "dataset_kind": "public_simulation_demo",
        "updates_per_episode": steps,
        "episodes_per_topology": len([row for row in metadata if row['topology'] == topologies[0]]),
        "policies": list(policies), "topologies": list(topologies),
        "dataset_scale": "Short demonstration" if steps == 200 and all(len([row for row in metadata if row['topology'] == topo]) == 2 for topo in topologies) else "New independent simulation",
        "graph_sampling": "The first two seeded graphs per topology use supplied reference seeds. Additional graph and reset seeds use separate SeedSequence child draws. Every policy shares each run's graph and reset seed.",
        "historical_figure_seeds": "Generated runs use the graph sampling described above and compute new trajectories; the original Figure 8 curves are supplied separately as saved plot data.",
        "state_timing": "step=0 is the initial state; step=t is the state after t updates. Cooperation, Gini, resources, pools and allocation diagnostics all refer to that current observation.",
        "reward_timing": "preceding_transition_reward_mean is 0 at step 0 and the reward from update t-1 to t at step t.",
        "rules": {"M2": "sender degree groups <=2, 3, 4..6, >=7", "Interpolation": "k=13, raw pool / local theoretical capacity p_max", "consumption": "Equation 6: node-degree threshold"},
        "allocation_diagnostics": "At the terminal state, self allocation and offer Gini describe the policy's next proposed allocation, which is not applied.",
        "config": config, "environments": environments,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "model_sha256": hashlib.sha256((ROOT / "models/gnn.pt").read_bytes()).hexdigest() if "agent" in policies else None,
    }
    if "agent" in policies:
        import torch
        record["runtime"]["torch"] = torch.__version__
        record["runtime"]["device"] = str(next(policies["agent"].parameters()).device)
    return datasets, record


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10, help="Updates per episode (default 10; bundled short demo uses 200).")
    parser.add_argument("--episodes", type=int, default=2, help="Independent graph runs per topology (default 2; manuscript Figure 8 uses 50).")
    parser.add_argument("--policy", default="all")
    parser.add_argument("--topology", choices=("all", *TOPOLOGIES), default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "paper_data", help="Directory containing six_policy_dynamics/episode_graph_metadata.csv.")
    parser.add_argument("--config", type=Path, default=ROOT / "environment.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.steps <= 0 or args.episodes <= 0:
        parser.error("--steps and --episodes must be positive.")
    try:
        canonical = None if args.policy == "all" else canonical_policy_name(args.policy)
    except ValueError as error:
        parser.error(str(error))
    names = SOURCE_POLICIES if canonical is None else (canonical,)
    if "agent" in names:
        import torch
        torch.set_num_threads(1)
    policies = {name: load_replay_policy(name, device=args.device) for name in names}
    config = load_config(args.config)
    with (args.data_dir / "six_policy_dynamics/episode_graph_metadata.csv").open(encoding="utf-8", newline="") as handle:
        saved = list(csv.DictReader(handle))
    topologies = tuple(TOPOLOGY_LABELS) if args.topology == "all" else (TOPOLOGIES[args.topology],)
    metadata = reference_metadata(config, saved, episodes=args.episodes, topologies=topologies)
    datasets, record = run_reference_simulations(config, metadata, policies, steps=args.steps)
    output = args.output_dir or ROOT / "results" / f"simulation_{args.policy}_{args.topology}_{args.steps}updates_{args.episodes}runs"
    output.mkdir(parents=True, exist_ok=True)
    csv_dir = output / "six_policy_dynamics"
    csv_dir.mkdir(exist_ok=True)
    for filename, rows in datasets.items():
        _write_csv(csv_dir / filename, rows)
    (csv_dir / "environment.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "run_config.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved independent simulation to {output}")


if __name__ == "__main__":
    main()
