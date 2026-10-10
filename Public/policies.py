"""Common policy names and loaders; PyTorch is loaded only for RL-Agent."""

from __future__ import annotations

if __package__:
    from .mechanisms import EqualPolicy, InterpolationPolicy, ProportionalPolicy, load_m1, load_m2
else:
    from mechanisms import EqualPolicy, InterpolationPolicy, ProportionalPolicy, load_m1, load_m2


POLICY_NAMES = ("agent", "m1", "m2", "proportional", "equal", "interpolation")
POLICY_LABELS = {
    "agent": "RL-Agent",
    "m1": "M1",
    "m2": "M2",
    "proportional": "Proportional",
    "equal": "Equal",
    "interpolation": "Interpolation",
}
_ALIASES = {
    "gnn": "agent",
    "rl-agent": "agent",
    "rl": "agent",
    "prop": "proportional",
    "uniform": "equal",
    "adaptive": "interpolation",
    "pool-power-mix": "interpolation",
}


def canonical_policy_name(name: str) -> str:
    normalized = str(name).strip().lower().replace("_", "-")
    normalized = _ALIASES.get(normalized, normalized)
    if normalized not in POLICY_NAMES:
        raise ValueError(f"Unknown policy {name!r}; choose from {', '.join(POLICY_NAMES)}.")
    return normalized


def load_policy(
    name: str,
    *,
    device: str = "cpu",
    pool_power_k: float | None = None,
):
    """Load saved policies or instantiate a baseline without importing training code."""
    name = canonical_policy_name(name)
    if name == "agent":
        if __package__:
            from .gnn import load_gnn
        else:
            from gnn import load_gnn
        return load_gnn(device=device)
    if name == "m1":
        return load_m1()
    if name == "m2":
        return load_m2()
    if name == "proportional":
        return ProportionalPolicy()
    if name == "equal":
        return EqualPolicy()
    return InterpolationPolicy(power_k=13.0 if pool_power_k is None else pool_power_k)
