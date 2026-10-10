"""Run short SPGG simulations with six published allocation policies."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

if __package__:
    from .env import (
        RewardConfig, SPGGConfig, SPGGEnv, make_barabasi_albert_graph,
        make_erdos_renyi_graph, make_random_regular_graph, make_watts_strogatz_graph,
    )
    from .policies import POLICY_NAMES, POLICY_LABELS, canonical_policy_name, load_policy
else:
    from env import (
        RewardConfig, SPGGConfig, SPGGEnv, make_barabasi_albert_graph,
        make_erdos_renyi_graph, make_random_regular_graph, make_watts_strogatz_graph,
    )
    from policies import POLICY_NAMES, POLICY_LABELS, canonical_policy_name, load_policy


TOPOLOGIES = {
    "regular": "regular", "ba": "scale_free", "scale_free": "scale_free",
    "er": "erdos_renyi", "erdos_renyi": "erdos_renyi",
    "ws": "small_world", "small_world": "small_world",
}
ROOT = Path(__file__).resolve().parent
METRICS = ("gini", "mean_resource", "cooperation_rate", "total_resource", "nominal_cooperation_rate")
IDENTITY = ("policy", "topology", "graph_index", "graph_seed", "repeat", "episode_seed")


def load_config(path: str | Path | None = None) -> dict:
    with (Path(path) if path is not None else ROOT / "environment.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def build_environment(
    config: dict, *, topology: str = "regular", graph_index: int = 0,
    graph_seed: int | None = None, steps: int | None = None,
) -> tuple[SPGGEnv, int]:
    """Build a fixed graph; keep the original experiment's observation normalization."""
    topology = TOPOLOGIES[topology]
    if graph_index < 0:
        raise ValueError("graph_index must be non-negative.")
    if graph_seed is None:
        seeds = config["reference_graph_seeds"][topology]
        if graph_index >= len(seeds):
            raise ValueError(f"graph_index must be between 0 and {len(seeds) - 1} for {topology}.")
        graph_seed = int(seeds[graph_index])
    if graph_seed < 0:
        raise ValueError("graph_seed must be non-negative.")
    network = config["network"]
    count = int(network["num_nodes"])
    if topology == "regular":
        degree = int(network["regular_degree"])
        graph = make_random_regular_graph(count, degree, seed=graph_seed)
        target_degree = float(degree)
    elif topology == "scale_free":
        attachments = int(network["ba_attachments_per_new_node"])
        graph = make_barabasi_albert_graph(count, attachments, seed=graph_seed)
        target_degree = float(2 * attachments - attachments * (attachments + 1) / max(count, 1))
    elif topology == "erdos_renyi":
        probability = network.get("er_edge_prob")
        target_degree = float(network["er_target_mean_degree"])
        if probability is None:
            probability = target_degree / max(count - 1, 1)
        else:
            target_degree = float(probability) * (count - 1)
        graph = make_erdos_renyi_graph(count, float(probability), seed=graph_seed)
    else:
        degree = int(network["ws_degree"])
        graph = make_watts_strogatz_graph(count, degree, float(network["ws_rewiring_prob"]), seed=graph_seed)
        target_degree = float(degree)
    dynamics = dict(config["dynamics"])
    if steps is not None:
        dynamics["episode_length"] = int(steps)
    dynamics["num_nodes"] = count
    dynamics["target_mean_degree"] = target_degree
    return SPGGEnv(SPGGConfig(**dynamics, reward=RewardConfig(**config["reward"])), graph), int(graph_seed)


def episode_seed(seed_base: int, topology: str, graph_index: int, repeat: int) -> int:
    """Use the original fixed-graph repeat experiment's seed construction."""
    topology = TOPOLOGIES[topology]
    offset = sum((index + 1) * ord(char) for index, char in enumerate(topology))
    return int(np.random.SeedSequence([seed_base, offset, graph_index, repeat]).generate_state(1, dtype=np.uint64)[0])


def _metrics(observation: dict) -> dict:
    result = {
        "gini": float(np.asarray(observation["gini"]).item()),
        "mean_resource": float(np.mean(observation["resources"])),
        "cooperation_rate": float(np.mean(observation["x_actual"])),
        "total_resource": float(np.sum(observation["resources"])),
        "nominal_cooperation_rate": float(np.mean(observation["x_nominal"])),
    }
    if not all(np.isfinite(value) for value in result.values()):
        raise RuntimeError("Non-finite simulation metric encountered.")
    return result


def _csv_writer(stack: ExitStack, path: Path, columns: tuple | list) -> csv.DictWriter:
    handle = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    return writer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="all", help="all, agent, m1, m2, proportional, equal, interpolation (gnn/prop/adaptive aliases accepted).")
    parser.add_argument("--topology", choices=("all", *TOPOLOGIES), default="regular")
    parser.add_argument("--graph-index", type=int, default=0, help="Reference graph index (0..9).")
    parser.add_argument("--graph-seed", type=int, help="Override the reference graph seed.")
    parser.add_argument("--steps", type=int, default=10, help="Environment updates per run (default: 10).")
    parser.add_argument("--repeats", type=int, default=1, help="Repeats on the same fixed graph.")
    parser.add_argument("--seed", type=int, help="Base simulation seed (config default: 42).")
    parser.add_argument("--config", type=Path, default=ROOT / "environment.json")
    parser.add_argument("--pool-power-k", type=float, help="Override the raw/local Interpolation exponent (default: 13).")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-details", action="store_true", help="Also export node states and local allocation/transfer rows.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.repeats <= 0 or args.steps <= 0:
        parser.error("--repeats and --steps must be positive.")
    if args.graph_index < 0 or (args.graph_seed is not None and args.graph_seed < 0):
        parser.error("Graph index and seed must be non-negative.")
    if args.pool_power_k is not None and (not np.isfinite(args.pool_power_k) or args.pool_power_k < 0):
        parser.error("--pool-power-k must be finite and non-negative.")
    try:
        names = POLICY_NAMES if args.policy == "all" else (canonical_policy_name(args.policy),)
    except ValueError as error:
        parser.error(str(error))
    config = load_config(args.config)
    seed_base = int(config["seed"]) if args.seed is None else args.seed
    if seed_base < 0:
        parser.error("Simulation seed must be non-negative.")
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    if "agent" in names:
        import torch
        torch.set_num_threads(1)
        runtime["torch"] = torch.__version__
    policies = {name: load_policy(name, device=args.device, pool_power_k=args.pool_power_k) for name in names}
    topologies = tuple(dict.fromkeys(TOPOLOGIES.values())) if args.topology == "all" else (TOPOLOGIES[args.topology],)
    environments = {
        topology: build_environment(config, topology=topology, graph_index=args.graph_index,
                                    graph_seed=args.graph_seed, steps=args.steps)
        for topology in topologies
    }
    graph_tag = f"graph{args.graph_index}" if args.graph_seed is None else f"graphseed{args.graph_seed}"
    output_dir = (args.output_dir or ROOT / "results" / f"{args.topology}_{graph_tag}_{args.policy}_{args.steps}steps_{args.repeats}repeats_seed{seed_base}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    final_rows, summary_rows, graphs = [], [], []
    with ExitStack() as stack:
        trajectories = _csv_writer(stack, output_dir / "trajectories.csv", (*IDENTITY, "step", *METRICS))
        edges = _csv_writer(stack, output_dir / "graph_edges.csv", ("topology", "graph_seed", "source", "target"))
        nodes = allocations = None
        if args.save_details:
            nodes = _csv_writer(stack, output_dir / "nodes.csv", (*IDENTITY, "step", "node", "degree", "resource", "nominal_strategy", "actual_strategy", "investment", "unit_investment", "pool_raw", "pool_grown", "income", "payoff", "consumption"))
            allocations = _csv_writer(stack, output_dir / "allocations.csv", (*IDENTITY, "from_step", "to_step", "sender", "receiver", "fraction", "transferred_resource"))
        for topology, (env, graph_seed) in environments.items():
            graphs.append({"topology": topology, "graph_seed": graph_seed, "num_nodes": env.num_nodes,
                           "mean_degree": env.graph_mean_degree, "environment": asdict(env.config)})
            for source, neighbors in enumerate(env.graph.neighbors):
                for target in neighbors:
                    if source < target:
                        edges.writerow({"topology": topology, "graph_seed": graph_seed, "source": source, "target": target})
            senders, receivers = np.nonzero(env.graph.local_mask)
            for name, policy in policies.items():
                runs = []
                for repeat in range(args.repeats):
                    seed = episode_seed(seed_base, topology, args.graph_index, repeat)
                    observation = env.reset(seed=seed)
                    identity = {"policy": name, "topology": topology, "graph_index": args.graph_index,
                                "graph_seed": graph_seed, "repeat": repeat, "episode_seed": seed}
                    info = {key: np.zeros(env.num_nodes) for key in ("income", "payoff", "consumption")}
                    for step in range(args.steps + 1):
                        trajectories.writerow({**identity, "step": step, **_metrics(observation)})
                        if nodes is not None:
                            for node in range(env.num_nodes):
                                nodes.writerow({**identity, "step": step, "node": node,
                                    "degree": int(observation["degrees"][node]), "resource": float(observation["resources"][node]),
                                    "nominal_strategy": int(observation["x_nominal"][node]), "actual_strategy": int(observation["x_actual"][node]),
                                    **{key: float(observation[key][node]) for key in ("investment", "unit_investment", "pool_raw", "pool_grown")},
                                    **{key: float(info[key][node]) for key in ("income", "payoff", "consumption")}})
                        if step == args.steps:
                            break
                        observation, _, done, info = env.step(policy.allocate(observation))
                        if done != (step + 1 == args.steps):
                            raise RuntimeError("Environment termination does not match the requested step count.")
                        if allocations is not None:
                            for sender, receiver in zip(senders, receivers):
                                allocations.writerow({**identity, "from_step": step, "to_step": step + 1,
                                    "sender": int(sender), "receiver": int(receiver),
                                    "fraction": float(info["allocation_matrix"][sender, receiver]),
                                    "transferred_resource": float(info["transfer_matrix"][sender, receiver])})
                    final = {**identity, "steps": args.steps,
                             **{f"final_{key}": value for key, value in _metrics(observation).items()}}
                    runs.append(final)
                    final_rows.append(final)
                    print(f"{topology} {POLICY_LABELS[name]} {repeat + 1}/{args.repeats}: step={args.steps}, Gini={final['final_gini']:.6f}", flush=True)
                summary = {"policy": name, "topology": topology, "graph_index": args.graph_index,
                           "graph_seed": graph_seed, "steps": args.steps, "count_runs": len(runs), "std_ddof": 0}
                for key in METRICS:
                    values = np.asarray([run[f"final_{key}"] for run in runs])
                    summary.update({f"final_{key}_mean": float(values.mean()), f"final_{key}_std": float(values.std(ddof=0))})
                summary_rows.append(summary)
        for filename, rows in (("episodes.csv", final_rows), ("summary.csv", summary_rows)):
            _csv_writer(stack, output_dir / filename, list(rows[0])).writerows(rows)
    model_files = {"agent": "gnn.pt", "m1": "m1.json", "m2": "m2.json"}
    record = {
        "policies": list(names), "rules": "public_simulation",
        "interpolation_normalization": "raw_pool_over_local_theoretical_capacity",
        "pool_power_k": args.pool_power_k if args.pool_power_k is not None else 13.0,
        "topologies": list(topologies), "graph_index": args.graph_index, "seed_base": seed_base,
        "steps": args.steps, "repeats": args.repeats, "save_details": args.save_details,
        "input_config": config, "graphs": graphs, "runtime": runtime,
        "model_sha256": {name: hashlib.sha256((ROOT / "models" / model_files[name]).read_bytes()).hexdigest() for name in names if name in model_files},
        "episode_seed_method": "SeedSequence([seed_base, topology_offset, graph_index, repeat]) -> uint64",
        "step_convention": "step=0 is the initial state; step=t is after t environment updates.",
        "details_convention": "Allocation from_step=t produces state to_step=t+1. Node income/payoff/consumption refer to the preceding transition and are zero at step=0; other node fields describe the current state.",
        "statistic": "Final-step metrics across repeats on the same fixed graph; population std (ddof=0).",
    }
    (output_dir / "run_config.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
