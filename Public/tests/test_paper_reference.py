"""Check manuscript settings, fitted profiles and regenerated reference data."""

import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechanisms import load_m1, load_m2
from replay_paper_dynamics import (
    METRICS, SOURCE_POLICIES, load_replay_policy, reference_metadata,
    run_reference_simulations,
)
from simulate import load_config

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def open_csv(path):
    return (gzip.open(path, "rt", encoding="utf-8-sig", newline="") if path.suffix == ".gz"
            else path.open(encoding="utf-8-sig", newline=""))


def read_rows(path):
    with open_csv(path) as handle:
        return list(csv.DictReader(handle))


class PaperReferenceTests(unittest.TestCase):
    def test_manifest_identifies_and_checks_each_bundled_dataset(self):
        manifest = json.loads((ROOT / "paper_data/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["figures"]["six_policy_dynamics"]["data_kind"],
                         "regenerated_public_simulation_demo")
        for record in manifest["files"]:
            path = ROOT / "paper_data" / record["file"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])
            if record.get("format") == "json":
                json.loads(path.read_text(encoding="utf-8"))
                continue
            with open_csv(path) as handle:
                self.assertEqual(sum(1 for _ in csv.DictReader(handle)), record["rows"])
            if record.get("compression") == "gzip":
                digest = hashlib.sha256()
                with gzip.open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                self.assertEqual(digest.hexdigest(), record["uncompressed_sha256"])

    def test_m1_reference_bins_match_the_deployed_profile(self):
        policy = load_m1()
        rows = read_rows(ROOT / "paper_data/m1_resource_conditioned/binned_unitinv_equal_profile.csv")
        self.assertEqual(len(rows), 14)
        self.assertEqual({row["row_kind"] for row in rows}, {"reference_bin"})
        rows.sort(key=lambda row: int(row["order_index"]))
        for index, row in enumerate(rows):
            self.assertEqual(float(row["bin_left"]), policy.profile.edges[index])
            self.assertEqual(float(row["bin_right"]), policy.profile.edges[index + 1])
            expected = [float(row[key]) for key in
                        ("weight_unit_investment", "weight_equal", "weight_self")]
            np.testing.assert_allclose(
                policy.profile.weights_for_resource(float(row["ego_mean_resource"])),
                expected, rtol=0, atol=5e-16,
            )
            self.assertEqual(float(row["ego_resource_x"]), float(row["ego_mean_resource_effective"]))
        self.assertLess(float(rows[-1]["ego_resource_x"]), float(rows[-1]["ego_mean_resource"]))

    def test_fitted_curves_match_the_published_m2_parameters(self):
        policy = load_m2()
        rows = read_rows(ROOT / "paper_data/m2_degree_conditioned/degree_conditioned_profile.csv")
        self.assertEqual(sum(row["row_kind"] == "reference_bin" for row in rows), 64)
        fitted = [row for row in rows if row["row_kind"] == "fitted_curve"]
        self.assertEqual(len(fitted), 1024)
        for row in fitted:
            expected = [float(row[key]) for key in
                        ("weight_unit_investment", "weight_equal", "weight_self")]
            np.testing.assert_allclose(
                policy.profiles[row["sender_degree_bin"]].weights_for_resource(
                    float(row["ego_mean_resource"])),
                expected, rtol=0, atol=5e-16,
            )

    def test_main_and_reference_configuration_use_manuscript_settings(self):
        config = load_config()
        reference = load_config(ROOT / "paper_data/six_policy_dynamics/environment.json")
        self.assertEqual(config, reference)
        self.assertEqual(config["network"]["num_nodes"], 50)
        dynamics = config["dynamics"]
        for key, value in {"initial_resource": 20, "alpha": 0.5, "r": 0.5,
                           "p_c": 50, "resource_consumption_rate": 0.05,
                           "kappa": 1, "episode_length": 20000}.items():
            self.assertEqual(dynamics[key], value)
        self.assertEqual(dynamics["resource_consumption_threshold_mode"], "degree")
        self.assertEqual(config["reward"]["lambda_mean_resource"], 0.027)
        self.assertEqual(config["reward"]["lambda_total_resource"], 0)
        self.assertEqual(load_replay_policy("interpolation").power_k, 13)
        m2 = load_replay_policy("m2")
        self.assertEqual([m2.degree_bin(degree) for degree in (0, 1, 2, 3, 4, 6, 7, 20)],
                         ["Q1:2", "Q1:2", "Q1:2", "Q2:3", "Q3:4-6", "Q3:4-6",
                          "Q4:7-19", "Q4:7-19"])

    def test_fresh_policy_runs_match_the_bundled_current_state_prefix(self):
        if TORCH_AVAILABLE:
            import torch
            torch.set_num_threads(1)
        data = ROOT / "paper_data/six_policy_dynamics"
        saved = read_rows(data / "episode_graph_metadata.csv")
        config = load_config(data / "environment.json")
        topologies = ("regular", "scale_free", "erdos_renyi", "small_world")
        metadata = reference_metadata(config, saved, episodes=2, topologies=topologies)
        names = SOURCE_POLICIES if TORCH_AVAILABLE else SOURCE_POLICIES[:-1]
        policies = {name: load_replay_policy(name) for name in names}
        actual, _ = run_reference_simulations(config, metadata, policies, steps=3)
        reference = {(row["topology"], row["policy"], int(row["step"])): row
                     for row in read_rows(data / "policy_rollout_step_metrics.csv")}
        self.assertEqual(len(actual["policy_rollout_step_metrics.csv"]), len(names) * 4 * 4)
        for row in actual["policy_rollout_step_metrics.csv"]:
            expected = reference[row["topology"], row["policy"], row["step"]]
            for metric in METRICS:
                self.assertAlmostEqual(row[metric], float(expected[metric]), places=11)
            if row["step"] == 0:
                self.assertEqual(row["mean_resource_mean"], 20)
                self.assertEqual(row["resource_gini_mean"], 0)
                self.assertEqual(row["preceding_transition_reward_mean"], 0)

    def test_reference_rows_are_complete_and_final_summaries_use_step_200(self):
        data = ROOT / "paper_data/six_policy_dynamics"
        rows = read_rows(data / "policy_rollout_step_metrics.csv")
        self.assertEqual(len(rows), 6 * 4 * 201)
        groups = {}
        for row in rows:
            groups.setdefault((row["topology"], row["policy"]), []).append(row)
            self.assertEqual(int(row["count_episodes"]), 2)
            self.assertTrue(0 <= float(row["resource_gini_mean"]) <= 1)
        for series in groups.values():
            self.assertEqual({int(row["step"]) for row in series}, set(range(201)))
        for row in read_rows(data / "topology_summary.csv"):
            final = next(item for item in groups[row["topology"], row["policy"]]
                         if item["step"] == "200")
            for summary, metric in (("final_gini_mean", "resource_gini_mean"),
                                    ("final_cooperation_mean", "cooperation_rate_mean"),
                                    ("final_mean_resource_mean", "mean_resource_mean")):
                self.assertEqual(float(row[summary]), float(final[metric]))

    def test_additional_independent_graph_runs_work_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            subprocess.run([sys.executable, str(ROOT / "replay_paper_dynamics.py"),
                            "--policy", "m2", "--topology", "er", "--steps", "2",
                            "--episodes", "3", "--output-dir", str(output)],
                           check=True, capture_output=True, text=True)
            graphs = read_rows(output / "six_policy_dynamics/episode_graph_metadata.csv")
            self.assertEqual(len(graphs), 3)
            self.assertEqual(len({row["graph_seed"] for row in graphs}), 3)
            self.assertEqual(len({row["episode_seed"] for row in graphs}), 3)
            rows = read_rows(output / "six_policy_dynamics/policy_rollout_step_metrics.csv")
            self.assertEqual({int(row["step"]) for row in rows}, {0, 1, 2})
            self.assertTrue(all(int(row["count_episodes"]) == 3 for row in rows))


if __name__ == "__main__":
    unittest.main()
