from dataclasses import dataclass
from typing import Callable
from matplotlib.axes import Axes
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Scenario:
    name: str
    initial_inventory: float
    target_inv_coverage_days: float
    inv_adjustment_time_days: float
    demand: Callable[[float], float]
    model_days: int = 100


def demand_step_change(t: float, initial_rate: float, subsequent_rate: float, change_day: float) -> float:
    return initial_rate if t < change_day else subsequent_rate


def sold(t: float, scenario: Scenario) -> float:
    return scenario.demand(t)


def ordered(t: float, I: float, scenario: Scenario) -> float:
    """
    Proprietor knows demand at time t. She orders enough
    to fill the demand, as well as enough to make up present
    shortfall over a period of INV_ADJUSTMENT_TIME_DAYS.
    """
    desired_inv = scenario.demand(t) * scenario.target_inv_coverage_days
    shortfall_makeup = (desired_inv - I) / scenario.inv_adjustment_time_days
    return max(scenario.demand(t) + shortfall_makeup, 0)


def deriv(t: float, I: float, scenario: Scenario) -> float:
    """The rate of change of inventory

    Equal to ordered - sold
    """
    return ordered(t, I, scenario) - sold(t, scenario)


def plot_result(ode_sol, scenario: Scenario, ax: Axes):
    ax.plot(ode_sol.t, ode_sol.y[0])
    ax.grid(True)
    ax.set_title(scenario.name)
    ax.set_xlabel("Time (days)")
    ax.set_ybound(lower=0)
    ax.set_ylabel("Cars")


def get_scenarios() -> list[Scenario]:
    return [
        Scenario(
            "No delays; demand from 10 to 12 at day 20",
            100,
            10,
            5,
            lambda t: demand_step_change(t, 10, 12, 20),
        ),
        Scenario(
            "No delays; demand from 10 to 3 at day 20",
            100,
            10,
            5,
            lambda t: demand_step_change(t, 10, 3, 20),
        )
    ]


def main():
    scenarios = get_scenarios()

    _, axs = plt.subplots(
        nrows=len(scenarios),
        layout="constrained",
    )

    if isinstance(axs, Axes):
        axs = [axs]

    for s, ax in zip(scenarios, axs):
        t_points = np.linspace(0, s.model_days, s.model_days * 10)
        ode_sol = solve_ivp(
            deriv,
            (t_points.min(), t_points.max()),
            [s.initial_inventory],
            t_eval=t_points,
            args=(s,),
            rtol=1e-8,
            atol=1e-10,
            max_step=0.5,
        )

        if ode_sol.success:
            plot_result(ode_sol, s, ax)
        else:
            raise RuntimeError("ODE solver failed")

    plt.show()

    return


if __name__ == "__main__":
    main()
