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


def simulate(scenario: Scenario) -> SimulationResult:
    t_points = np.linspace(0, scenario.model_days,
                           scenario.model_days, dtype=np.int64)

    inventory = ordered = np.zeros(scenario.model_days, dtype=np.int64)
    demand = np.vectorize(scenario.demand)(t_points)

    inventory[0] = scenario.initial_inventory

    for t in t_points[1:]:
        current_inv = inventory[t - 1]
        sold = max(demand[t - 1], 0)

        desired_inv = scenario.target_inv_coverage_days * demand[t - 1]
        shortfall = desired_inv - current_inv // scenario.target_inv_coverage_days
        current_order = max(shortfall, 0)

        inventory[t] = current_inv - sold + current_order
        ordered[t] = current_order

    return SimulationResult(
        scenario,
        t_points,
        inventory,
        demand,
        ordered,
    )
