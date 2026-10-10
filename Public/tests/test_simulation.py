"""Exercise a copied release, its CSV contracts, and resource accounting."""

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class StandaloneSimulationTests(unittest.TestCase):
    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is needed for all six policies")
    def test_copied_release_runs_six_policies_on_four_topologies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "release"
            shutil.copytree(ROOT, release, ignore=shutil.ignore_patterns("__pycache__", "results"))
            command = [sys.executable, str(release / "simulate.py"), "--policy", "all",
                       "--topology", "all", "--steps", "3", "--output-dir"]
            first, second = root / "first", root / "second"
            for output in (first, second):
                subprocess.run([*command, str(output)], cwd=root, check=True, capture_output=True, text=True)
            for filename in ("trajectories.csv", "episodes.csv", "summary.csv", "graph_edges.csv"):
                self.assertEqual((first / filename).read_bytes(), (second / filename).read_bytes())
            rows = read_rows(first / "trajectories.csv")
            self.assertEqual(len(rows), 6 * 4 * 4)
            self.assertEqual(len(read_rows(first / "episodes.csv")), 24)
            self.assertEqual(len(read_rows(first / "summary.csv")), 24)
            self.assertEqual({row["policy"] for row in rows},
                             {"agent", "m1", "m2", "proportional", "equal", "interpolation"})
            for topology in {row["topology"] for row in rows}:
                initial = [row for row in rows if row["topology"] == topology and row["step"] == "0"]
                self.assertEqual(len(initial), 6)
                self.assertEqual(len({(row["episode_seed"], row["gini"], row["cooperation_rate"], row["mean_resource"]) for row in initial}), 1)
            for row in rows:
                self.assertTrue(0 <= float(row["gini"]) <= 1)
                self.assertTrue(0 <= float(row["cooperation_rate"]) <= 1)
                self.assertGreaterEqual(float(row["mean_resource"]), 0)
            record = json.loads((first / "run_config.json").read_text())
            self.assertEqual(record["rules"], "public_simulation")
            self.assertEqual(record["interpolation_normalization"],
                             "raw_pool_over_local_theoretical_capacity")
            self.assertEqual(record["pool_power_k"], 13.0)
            for graph in record["graphs"]:
                self.assertEqual(graph["environment"]["resource_consumption_threshold_mode"], "degree")
                self.assertEqual(graph["environment"]["reward"]["lambda_mean_resource"], 0.027)

    def test_rule_run_avoids_torch_and_details_balance_resources(self):
        # Block torch imports to check the NumPy-only path even when torch is installed.
        wrapper = """
import builtins, runpy, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise AssertionError('Rule simulation imported torch')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
script = sys.argv[1]
sys.path.insert(0, str(__import__('pathlib').Path(script).parent))
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
"""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            subprocess.run([sys.executable, "-c", wrapper, str(ROOT / "simulate.py"),
                            "--policy", "m2", "--topology", "er", "--steps", "3",
                            "--repeats", "2", "--save-details", "--output-dir", str(output)],
                           check=True, capture_output=True, text=True)
            nodes = read_rows(output / "nodes.csv")
            allocations = read_rows(output / "allocations.csv")
            self.assertEqual(len(nodes), 2 * 4 * 50)
            self.assertEqual({int(row["step"]) for row in nodes}, {0, 1, 2, 3})
            states = {(int(row["repeat"]), int(row["step"]), int(row["node"])): row for row in nodes}
            incoming, fractions = {}, {}
            for row in allocations:
                repeat, before, after = int(row["repeat"]), int(row["from_step"]), int(row["to_step"])
                self.assertEqual(after, before + 1)
                sender, receiver = int(row["sender"]), int(row["receiver"])
                key = (repeat, after, receiver)
                incoming[key] = incoming.get(key, 0.0) + float(row["transferred_resource"])
                key = (repeat, before, sender)
                fractions[key] = fractions.get(key, 0.0) + float(row["fraction"])
                self.assertGreaterEqual(float(row["fraction"]), 0)
            np.testing.assert_allclose(list(fractions.values()), 1, atol=1e-6)
            for (repeat, step, node), row in states.items():
                if step == 0:
                    self.assertEqual(float(row["income"]), 0)
                    continue
                previous = states[repeat, step - 1, node]
                income = incoming[repeat, step, node]
                self.assertAlmostEqual(float(row["income"]), income)
                expected = float(previous["resource"]) - float(previous["investment"]) + income - float(row["consumption"])
                self.assertAlmostEqual(float(row["resource"]), expected)


if __name__ == "__main__":
    unittest.main()
