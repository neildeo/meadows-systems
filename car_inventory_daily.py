from dataclasses import dataclass
from typing import Callable
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Scenario:
    name: str
    initial_inventory: int
    target_inv_coverage_days: int
    inv_adjustment_time_days: int
    demand: Callable[[int], int]
    model_days: int = 100


@dataclass(frozen=True)
class SimulationResult:
    scenario: Scenario
    time: NDArray[np.int64]
    inventory: NDArray[np.int64]
    demand: NDArray[np.int64]
    ordered: NDArray[np.int64]
    sold: NDArray[np.int64]


def simulate(scenario: Scenario) -> SimulationResult:
    n = scenario.model_days
    t_points = np.arange(n + 1)

    inventory = np.zeros(n + 1, dtype=np.int64)
    ordered = np.zeros(n, dtype=np.int64)
    sold = np.zeros(n, dtype=np.int64)

    demand = np.array(
        [scenario.demand(t) for t in range(n)],
        dtype=np.int64,
    )

    inventory[0] = scenario.initial_inventory

    for t in range(n):
        current_inv = inventory[t]

        desired_inv = (
            scenario.target_inv_coverage_days * demand[t]
        )

        shortfall = desired_inv - current_inv
        correction = shortfall / scenario.inv_adjustment_time_days

        ordered[t] = max(0, round(demand[t] + correction))

        # Assume orders are delivered before any sales, i.e. at start of day
        sold[t] = min(
            demand[t],
            current_inv + ordered[t],
        )

        inventory[t + 1] = (
            current_inv + ordered[t] - sold[t]
        )

    return SimulationResult(
        scenario,
        t_points,
        inventory,
        demand,
        ordered,
        sold,
    )
