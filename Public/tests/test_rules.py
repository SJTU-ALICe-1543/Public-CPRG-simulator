"""Hand-calculated checks for the allocation rules and consumption equations."""

from pathlib import Path
import sys
import unittest

import numpy as np


# Keep these tests usable after copying Public into a standalone directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import SPGGConfig, SPGGEnv, gini_coefficient
from mechanisms import EqualPolicy, InterpolationPolicy, M1Policy, ProportionalPolicy, load_m2
from policies import load_policy


def path_observation():
    """Three pools on a path, with receiver unit investments 2, 0 and 6."""
    return {
        "local_mask": np.array([[True, True, False],
                                [True, True, True],
                                [False, True, True]]),
        "unit_investment": np.array([2.0, 0.0, 6.0]),
    }


class AllocationRuleTests(unittest.TestCase):
    def test_equal_and_proportional_receiver_weights(self):
        observation = path_observation()
        np.testing.assert_allclose(
            EqualPolicy().allocate(observation),
            [[0.5, 0.5, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.0, 0.5, 0.5]],
        )
        np.testing.assert_allclose(
            ProportionalPolicy().allocate(observation),
            [[1.0, 0.0, 0.0], [0.25, 0.0, 0.75], [0.0, 0.0, 1.0]],
        )

    def test_proportional_uses_equal_fallback_only_for_empty_local_pools(self):
        observation = path_observation()
        observation["unit_investment"] = np.array([0.0, 0.0, 6.0])
        np.testing.assert_allclose(
            ProportionalPolicy().allocate(observation),
            [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        )
        observation["unit_investment"] = np.zeros(3)
        np.testing.assert_allclose(
            ProportionalPolicy().allocate(observation), EqualPolicy().allocate(observation),
        )

    def test_default_interpolation_uses_raw_pool_and_local_capacity(self):
        observation = path_observation()
        observation.update(pool_raw=np.array([4.0, 100.0, 0.0]),
                           p_max=np.array([10.0, 15.0, 10.0]),
                           pool_grown=np.array([0.0, 0.0, 100.0]),
                           p_c=np.array(1000.0), mean_degree=np.array(999.0))
        policy = InterpolationPolicy()
        self.assertEqual(policy.power_k, 13.0)
        # Local capacities 10,15,10 give weights .4**13,1,0 despite
        # conflicting grown pools and network mean-degree fields.
        first_equal_half = 0.4 ** 13 / 2.0
        np.testing.assert_allclose(
            policy.allocate(observation),
            [[1.0 - first_equal_half, first_equal_half, 0.0],
             [1 / 3, 1 / 3, 1 / 3], [0.0, 0.0, 1.0]],
            rtol=0.0, atol=1e-14,
        )

    def test_interpolation_exponent_override(self):
        observation = path_observation()
        observation.update(pool_raw=np.array([5.0, 0.0, 10.0]),
                           p_max=np.array(10.0))
        np.testing.assert_allclose(
            InterpolationPolicy(power_k=2).allocate(observation),
            [[0.875, 0.125, 0.0], [0.25, 0.0, 0.75], [0.0, 0.5, 0.5]],
        )

    def test_interpolation_handles_zero_capacity_and_saturated_pools(self):
        observation = path_observation()
        observation.update(pool_raw=np.array([0.0, 10.0, 20.0]),
                           p_max=np.array([0.0, 10.0, 10.0]))
        np.testing.assert_allclose(
            InterpolationPolicy().allocate(observation),
            [[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.0, 0.5, 0.5]],
        )

    def test_m1_bins_by_ego_mean_and_keeps_self_allocation_local(self):
        observation = path_observation()
        observation["resources"] = np.array([0.0, 30.0, 0.0])
        policy = M1Policy({"bin_edges_resource": [0.0, 12.0, 100.0],
                           "bin_weight_rows": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]})
        # Ego means are 15, 10, 15: self, proportional, self.
        np.testing.assert_allclose(
            policy.allocate(observation),
            [[1.0, 0.0, 0.0], [0.25, 0.0, 0.75], [0.0, 0.0, 1.0]],
        )

    def test_m2_degree_endpoints_and_outside_fitting_range(self):
        degrees = (0, 1, 2, 3, 4, 6, 7, 19, 20, 100)
        inside_and_upper = ("Q1:2", "Q2:3", "Q3:4-6", "Q3:4-6",
                            "Q4:7-19", "Q4:7-19", "Q4:7-19", "Q4:7-19")
        policy = load_m2()
        self.assertEqual(tuple(policy.degree_bin(degree) for degree in degrees),
                         ("Q1:2", "Q1:2", *inside_and_upper))
        self.assertEqual(load_policy("m2").degree_bin(1), "Q1:2")


class ResourceConsumptionTests(unittest.TestCase):
    def test_default_consumption_uses_each_nodes_degree_and_clips_resource_at_zero(self):
        env = SPGGEnv(SPGGConfig(episode_length=1), {0: [1], 1: [0, 2], 2: [1]})
        observation = env.reset(initial_resources=[0.5, 4.0, 10.0], initial_strategies=0, seed=9)
        np.testing.assert_allclose(env._compute_nominal_consumption(observation["resources"]), [1.0, 2.1, 1.45])
        after, reward, done, info = env.step(EqualPolicy().allocate(observation))
        self.assertTrue(done)
        np.testing.assert_array_equal(observation["investment"], 0.0)
        np.testing.assert_array_equal(info["income"], 0.0)
        # Degrees 1,2,1 give nominal costs 1, 2+.05*(4-2), 1+.05*(10-1).
        # The first cost is capped by the .5 resources available.
        np.testing.assert_allclose(info["consumption"], [0.5, 2.1, 1.45])
        np.testing.assert_allclose(after["resources"], [0.0, 1.9, 8.55])
        self.assertAlmostEqual(reward, 0.027 * (1.9 + 8.55) / 3)

    def test_investment_feasibility_pool_capacity_payoff_and_start_of_step_consumption(self):
        env = SPGGEnv(SPGGConfig(episode_length=1), {0: [1], 1: [0, 2], 2: [1]})
        observation = env.reset(initial_resources=[1.0, 3.0, 8.0], initial_strategies=1, seed=4)
        np.testing.assert_array_equal(observation["x_actual"], [0, 1, 1])
        np.testing.assert_allclose(observation["investment"], [0, 3, 5])
        np.testing.assert_allclose(observation["unit_investment"], [0, 1, 2.5])
        np.testing.assert_allclose(observation["pool_raw"], [1, 3.5, 3.5])
        np.testing.assert_allclose(observation["pool_capacity"], [25, 200 / 3, 100])
        np.testing.assert_allclose(observation["pool_grown"], [1.5, 5.25, 5.25])
        after, reward, _, info = env.step(EqualPolicy().allocate(observation))
        np.testing.assert_allclose(info["income"], [2.5, 5.125, 4.375])
        np.testing.assert_allclose(info["payoff"], [2.5, 2.125, -0.625])
        np.testing.assert_allclose(info["consumption"], [1, 2.05, 1.35])
        np.testing.assert_allclose(after["resources"], [2.5, 3.075, 6.025])
        self.assertAlmostEqual(reward, 0.027 * (2.5 + 3.075 + 6.025) / 3)

    def test_fermi_probabilities_and_synchronous_strategy_adoption(self):
        class FixedRandom:
            def __init__(self, draws):
                self.draws = iter(draws)

            def choice(self, neighbors):
                return neighbors[0]

            def random(self):
                return next(self.draws)

        env = SPGGEnv(SPGGConfig(), {0: [1], 1: [0]})
        strategies = np.array([0, 1], dtype=np.int8)
        payoff = np.array([0.0, np.log(3.0)])
        # kappa=1 gives probabilities 3/4 for node 0 and 1/4 for node 1.
        env.rng = FixedRandom([0.7, 0.2])
        np.testing.assert_array_equal(env._synchronous_fermi_update(strategies, payoff), [1, 0])
        env.rng = FixedRandom([0.8, 0.3])
        np.testing.assert_array_equal(env._synchronous_fermi_update(strategies, payoff), [0, 1])
        # Doubling kappa with a doubled payoff difference leaves probabilities unchanged.
        env.config.kappa = 2.0
        env.rng = FixedRandom([0.7, 0.2])
        np.testing.assert_array_equal(env._synchronous_fermi_update(strategies, payoff * 2), [1, 0])

    def test_paper_parameter_ranges(self):
        for parameters in ({"alpha": -0.1}, {"alpha": 1.1},
                           {"resource_consumption_rate": -0.1}, {"resource_consumption_rate": 1.1},
                           {"kappa": 0}, {"kappa": -1}, {"p_c": 0}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                SPGGConfig(**parameters)


class GiniTests(unittest.TestCase):
    def test_sorted_gini_matches_paper_pairwise_formula_including_tiny_resources(self):
        epsilon = 1e-8
        for resources in ([0, 0, 0], [1, 1, 1], [0, 1, 3], [0, 1e-12, 3e-12]):
            values = np.asarray(resources, dtype=np.float64)
            expected = np.abs(values[:, None] - values[None, :]).sum() / (
                2 * values.size ** 2 * (values.mean() + epsilon)
            )
            self.assertAlmostEqual(gini_coefficient(values, epsilon), expected, places=15)


if __name__ == "__main__":
    unittest.main()
