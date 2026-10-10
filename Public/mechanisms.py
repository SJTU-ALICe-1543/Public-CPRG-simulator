"""Rule-based allocation policies and saved M1/M2 mechanisms (NumPy only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np


def _local_mask(observation: Mapping[str, np.ndarray]) -> np.ndarray:
    mask = np.asarray(observation["local_mask"], dtype=bool)
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError("local_mask must be an N x N matrix.")
    if np.any(mask.sum(axis=1) == 0):
        raise ValueError("Each sender must have at least one eligible receiver.")
    return mask


def _uniform_allocation(mask: np.ndarray) -> np.ndarray:
    weights = mask.astype(np.float64)
    return weights / weights.sum(axis=1, keepdims=True)


def _proportional_allocation(mask: np.ndarray, unit_investment: np.ndarray) -> np.ndarray:
    contributions = np.asarray(unit_investment, dtype=np.float64)
    if contributions.shape != (len(mask),):
        raise ValueError("unit_investment must have length N.")
    weighted = mask.astype(np.float64) * contributions[None, :]
    sums = weighted.sum(axis=1, keepdims=True)
    positive = sums.squeeze(-1) > 0.0
    allocation = _uniform_allocation(mask)
    allocation[positive] = weighted[positive] / sums[positive]
    return allocation


class _AllocationPolicy:
    def __call__(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        return self.allocate(observation)


class EqualPolicy(_AllocationPolicy):
    """Share each sender's pool equally among itself and its neighbors."""

    def allocate(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        return _uniform_allocation(_local_mask(observation))


class ProportionalPolicy(_AllocationPolicy):
    """Weight receivers by unit investment, with equal sharing for empty pools."""

    def allocate(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        return _proportional_allocation(_local_mask(observation), observation["unit_investment"])


class InterpolationPolicy(_AllocationPolicy):
    """Blend equal and proportional allocation using raw/local pool fill, k=13."""

    def __init__(self, power_k: float = 13.0):
        self.power_k = float(power_k)
        if not np.isfinite(self.power_k) or self.power_k < 0.0:
            raise ValueError("power_k must be finite and non-negative.")

    def allocate(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        mask = _local_mask(observation)
        equal = _uniform_allocation(mask)
        proportional = _proportional_allocation(mask, observation["unit_investment"])
        pool = np.asarray(observation["pool_raw"], dtype=np.float64)
        capacity = np.asarray(observation["p_max"], dtype=np.float64)
        if pool.shape != (len(mask),):
            raise ValueError("Pool values must have length N.")
        if capacity.ndim == 0:
            capacity = np.full_like(pool, float(capacity))
        if capacity.shape != pool.shape:
            raise ValueError("p_max must be a scalar or have length N.")
        if not np.all(np.isfinite(pool)):
            raise ValueError("Raw pool values must be finite.")
        if not np.all(np.isfinite(capacity)) or np.any(capacity < 0.0):
            raise ValueError("Pool capacities must be finite and non-negative.")
        # p_max is the local theoretical capacity: p_c * (sender degree + 1)
        # in the dynamic environment, separate from cooperation-dependent capacity.
        fill = np.divide(np.clip(pool, 0.0, capacity), capacity,
                         out=np.zeros_like(pool), where=capacity > 1e-8)
        omega = np.power(fill, self.power_k)
        return omega[:, None] * equal + (1.0 - omega[:, None]) * proportional


class _ResourceProfile:
    """Resource-bin weights for proportional, equal and self allocation."""

    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.edges = np.asarray(parameters["bin_edges_resource"], dtype=np.float64)
        weights = np.clip(np.asarray(parameters["bin_weight_rows"], dtype=np.float64), 0.0, None)
        if self.edges.ndim != 1 or self.edges.size < 2 or np.any(np.diff(self.edges) <= 0):
            raise ValueError("Resource-bin edges must be strictly increasing.")
        if weights.shape != (self.edges.size - 1, 3):
            raise ValueError("Each resource bin needs three mixture weights.")
        sums = weights.sum(axis=1, keepdims=True)
        valid = sums.squeeze(-1) > 1e-12
        self.weights = np.full(weights.shape, 1.0 / 3.0, dtype=np.float64)
        self.weights[valid] = weights[valid] / sums[valid]

    def weights_for_resource(self, resource: float) -> np.ndarray:
        value = max(0.0, float(resource))
        mode = self.parameters.get("tail_cap_mode", "none")
        cap = self.parameters.get("tail_cap_resource")
        if cap is not None and mode == "hard":
            value = min(value, float(cap))
        elif cap is not None and mode == "soft" and value > float(cap):
            value = float(cap) + float(self.parameters.get("tail_cap_soft_scale", 0.25)) * (value - float(cap))
        if self.parameters.get("ego_resource_x_mode", "absolute") == "normalized":
            normalizer = self.parameters.get("ego_resource_normalizer")
            if normalizer is None or float(normalizer) <= 1e-12:
                raise ValueError("A normalized profile needs a positive resource normalizer.")
            value /= float(normalizer)
        index = int(np.clip(np.searchsorted(self.edges, value, side="right") - 1, 0, len(self.weights) - 1))
        return self.weights[index]


class _MixturePolicy(_AllocationPolicy):
    def _profile_for_sender(self, observation: Mapping[str, np.ndarray], sender: int) -> _ResourceProfile:
        raise NotImplementedError

    def allocate(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        mask = _local_mask(observation)
        resources = np.clip(np.asarray(observation["resources"], dtype=np.float64), 0.0, None)
        unit_investment = np.asarray(observation["unit_investment"], dtype=np.float64)
        if resources.shape != (len(mask),) or unit_investment.shape != (len(mask),):
            raise ValueError("resources and unit_investment must have length N.")
        equal = _uniform_allocation(mask)
        proportional = _proportional_allocation(mask, unit_investment)
        self_allocation = np.zeros(mask.shape, dtype=np.float64)
        allocation = np.zeros(mask.shape, dtype=np.float64)
        for sender in range(len(mask)):
            receivers = np.flatnonzero(mask[sender])
            if mask[sender, sender]:
                self_allocation[sender, sender] = 1.0
            else:
                self_allocation[sender, receivers] = 1.0 / float(receivers.size)
            resource = float(np.mean(resources[receivers]))
            w_prop, w_equal, w_self = self._profile_for_sender(observation, sender).weights_for_resource(resource)
            allocation[sender] = (
                w_prop * proportional[sender] + w_equal * equal[sender] + w_self * self_allocation[sender]
            )
        allocation = np.where(mask, allocation, 0.0)
        sums = allocation.sum(axis=1, keepdims=True)
        positive = sums.squeeze(-1) > 1e-12
        allocation[positive] /= sums[positive]
        allocation[~positive] = equal[~positive]
        return allocation


class M1Policy(_MixturePolicy):
    def __init__(self, parameters: dict):
        self.profile = _ResourceProfile(parameters)

    def _profile_for_sender(self, observation: Mapping[str, np.ndarray], sender: int) -> _ResourceProfile:
        return self.profile


class M2Policy(_MixturePolicy):
    def __init__(self, parameters: dict):
        self.profiles = {label: _ResourceProfile(profile) for label, profile in parameters["bin_profiles"].items()}
        self.degree_bins = parameters["degree_bins"]
        self.group_labels = tuple(str(group["bin_label"]) for group in sorted(
            self.degree_bins, key=lambda group: int(group["degree_left"])
        ))
        if len(self.group_labels) != 4:
            raise ValueError("M2 requires four degree-conditioned profiles.")
        if parameters["degree_selection"] != "degree_intervals":
            raise ValueError("M2 requires degree-interval selection.")

    def degree_bin(self, degree: int) -> str:
        """Appendix B.2: Q1 <=2, Q2=3, Q3=4..6, Q4 >=7."""
        if degree <= 2:
            return self.group_labels[0]
        if degree == 3:
            return self.group_labels[1]
        return self.group_labels[2 if degree <= 6 else 3]

    def _profile_for_sender(self, observation: Mapping[str, np.ndarray], sender: int) -> _ResourceProfile:
        degree = int(round(float(np.asarray(observation["degrees"], dtype=np.float64)[sender])))
        return self.profiles[self.degree_bin(degree)]


def _load_parameters(path: str | Path | None, filename: str) -> dict:
    resolved = Path(path) if path is not None else Path(__file__).parent / "models" / filename
    with resolved.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_m1(path: str | Path | None = None) -> M1Policy:
    return M1Policy(_load_parameters(path, "m1.json"))


def load_m2(path: str | Path | None = None) -> M2Policy:
    return M2Policy(_load_parameters(path, "m2.json"))
