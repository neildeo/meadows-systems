from dataclasses import dataclass
import dataclasses
from typing import Callable, Self
from math import ceil, sin, pi
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp, quad
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class PerfectInformation:
    pass


@dataclass(frozen=True)
class FixedLag:
    lag_days: float


@dataclass(frozen=True)
class RollingAvg:
    window_length: float


@dataclass(frozen=True)
class ExpSmoothing:
    time_constant_days: float


type PerceivedDemand = (
    PerfectInformation | FixedLag | RollingAvg | ExpSmoothing
)


@dataclass(frozen=True)
class Scenario:
    name: str
    initial_inventory: float
    target_inv_coverage_days: float
    inv_adjustment_time_days: float
    demand: Callable[[float], float]
    perceived_demand: PerceivedDemand = PerfectInformation()
    model_days: int = 100


def sold(t: float, scenario: Scenario) -> float:
    return scenario.demand(t)


def observed_demand(t: float, scenario: Scenario) -> float:
    match scenario.perceived_demand:
        case PerfectInformation():
            return scenario.demand(t)
        case FixedLag(lag_days=lag):
            return scenario.demand(max(t - lag, 0))
        case RollingAvg(window_length=l):
            def extended_demand(s): return scenario.demand(max(s, 0))
            return quad(
                extended_demand,
                t - l,
                t
            )[0] / l
        case _:
            raise NotImplementedError


def ordered(
    I: float,
    P: float,
    scenario: Scenario
) -> float:
    """
    Proprietor orders enough at time t to replace current demand, as well as enough to make up present shortfall over a period of INV_ADJUSTMENT_TIME_DAYS, based on her perception of demand P (which may differ from actual demand depending on the scenario).
    """
    desired_inv = P * scenario.target_inv_coverage_days
    shortfall_makeup = (desired_inv - I) / scenario.inv_adjustment_time_days
    return max(P + shortfall_makeup, 0)


def deriv(
    t: float,
    y: NDArray[np.float64],
    scenario: Scenario
) -> NDArray[np.float64]:
    """System derivative

    If P is modelled differentially (i.e. exp smoothing), y = (I, P).
    Otherwise, y = I.
    """
    # Add type validation: ExpSmoothing <=> len(y) == 2, else 1
    if isinstance(scenario.perceived_demand, ExpSmoothing):
        I = y[0]
        P = y[1]
        act = scenario.demand(t)
        smoothing_days = scenario.perceived_demand.time_constant_days

        return np.array([
            ordered(I, P, scenario) - sold(t, scenario),
            (act - P) / smoothing_days,
        ])
    else:
        I = y[0]
        obs = observed_demand(t, scenario)

        return np.array([ordered(I, obs, scenario) - sold(t, scenario)])


def initial_condition(scenario: Scenario) -> NDArray[np.float64]:
    if isinstance(scenario.perceived_demand, ExpSmoothing):
        return np.array([scenario.initial_inventory, scenario.demand(0)])
    else:
        return np.array([scenario.initial_inventory])


@dataclass(frozen=True)
class SimulationResult:
    scenario: Scenario
    time: NDArray[np.float64]
    inventory: NDArray[np.float64]
    actual_demand: NDArray[np.float64]
    perceived_demand: NDArray[np.float64]
    ordered: NDArray[np.float64]


def simulate(scenario: Scenario) -> SimulationResult:
    t_points = np.linspace(0, scenario.model_days, scenario.model_days * 10)
    ode_sol = solve_ivp(
        deriv,
        (t_points.min(), t_points.max()),
        initial_condition(scenario),
        t_eval=t_points,
        args=(scenario,),
        rtol=1e-8,
        atol=1e-10,
        max_step=0.5,
    )

    if not ode_sol.success:
        raise RuntimeError("ODE solver failed")

    D = np.vectorize(scenario.demand)(t_points)

    I = ode_sol.y[0]

    if isinstance(scenario.perceived_demand, ExpSmoothing):
        P = ode_sol.y[1]
    else:
        P = np.vectorize(
            lambda t: observed_demand(t, scenario)
        )(t_points)

    O = np.array([ordered(i, p, scenario) for i, p in zip(I, P)])

    return SimulationResult(
        scenario,
        t_points,
        I,
        D,
        P,
        O,
    )


@dataclass(frozen=True)
class Experiment:
    name: str
    scenarios: list[Scenario]

    @classmethod
    def compare_perception_regimes(
        cls,
        name: str,
        baseline: Scenario,
        mean_information_age_days: float,
    ) -> Self:
        # Validation: baseline is a perfect information scenario,
        # mean info age is positive
        if not isinstance(baseline.perceived_demand, PerfectInformation):
            raise ValueError(
                f"Expected a baseline scenario with perfect information, got {baseline}")

        if mean_information_age_days <= 0:
            raise ValueError(
                f"mean_information_age_days must be a positive number, received {mean_information_age_days}")

        fixed_lag = dataclasses.replace(
            baseline,
            name="Fixed lag",
            perceived_demand=FixedLag(mean_information_age_days)
        )

        rolling_avg = dataclasses.replace(
            baseline,
            name="Rolling average",
            perceived_demand=RollingAvg(mean_information_age_days * 2),
        )

        exp_smoothed = dataclasses.replace(
            baseline,
            name="Exponentially smoothed",
            perceived_demand=ExpSmoothing(mean_information_age_days),
        )

        return cls(
            name,
            [
                baseline,
                fixed_lag,
                rolling_avg,
                exp_smoothed,
            ]
        )

    def run(self) -> list[SimulationResult]:
        return [simulate(s) for s in self.scenarios]

    def plot(
        self,
        results: list[SimulationResult] | None = None,
        *,
        ncols: int | None = None,
    ) -> Figure:
        if results is None:
            results = self.run()

        if not results:
            raise ValueError("No simulation results to plot")

        panels = [
            PlotPanel(
                "Inventory",
                "Cars",
                lambda r: r.inventory,
            ),
            PlotPanel(
                "Perceived demand",
                "Cars/day",
                lambda r: r.perceived_demand,
            ),
            PlotPanel(
                "Order rate",
                "Cars/day",
                lambda r: r.ordered,
            )
        ]

        # Determine grid dimensions.
        n_panels = len(panels)

        if ncols is None:
            if n_panels <= 2:
                ncols = 1
            elif n_panels <= 6:
                ncols = 2
            else:
                ncols = 3

        if ncols < 1:
            raise ValueError("ncols must be positive")

        nrows = ceil(n_panels / ncols)

        fig = plt.figure(
            layout="constrained",
            figsize=(10, 6),
        )

        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(self.name)

        gs = fig.add_gridspec(
            nrows=nrows + 1,
            ncols=ncols,
            height_ratios=[0.25] + [1] * nrows,
        )

        legend_ax = fig.add_subplot(gs[0, :])
        legend_ax.set_axis_off()

        axs = []

        for i in range(n_panels):
            row, col = divmod(i, ncols)

            ax = fig.add_subplot(
                gs[row + 1, col],
                sharex=axs[0] if axs else None,
            )
            axs.append(ax)

        # Assign each scenario a consistent colour.
        cmap = plt.get_cmap("okabe_ito")
        colours = [
            cmap(i % cmap.N)
            for i in range(len(results))
        ]
        trajectory_alpha = 0.75

        # Render each quantity.
        for panel, ax in zip(panels, axs):
            for result, colour in zip(results, colours):
                ax.plot(
                    result.time,
                    panel.quantity(result),
                    color=colour,
                    alpha=trajectory_alpha,
                    linewidth=1.8,
                    label=result.scenario.name,
                )

            ax.set_title(panel.title)
            ax.set_ylabel(panel.ylabel)
            ax.grid(True, alpha=0.25)

        # Remove unused panels.
        for ax in axs[n_panels:]:
            fig.delaxes(ax)

        # Add actual demand as a reference trajectory.
        demand_ax = axs[1]
        reference = results[0]

        common_demand = all(
            np.array_equal(r.time, reference.time)
            and np.array_equal(
                r.actual_demand,
                reference.actual_demand,
            )
            for r in results
        )

        if common_demand:
            demand_ax.plot(
                reference.time,
                reference.actual_demand,
                color="0.35",
                alpha=trajectory_alpha,
                linestyle="--",
                linewidth=1.2,
                label="Actual demand",
            )
        else:
            for result, colour in zip(results, colours):
                demand_ax.plot(
                    result.time,
                    result.actual_demand,
                    color=colour,
                    alpha=trajectory_alpha,
                    linestyle="--",
                    linewidth=1.2,
                )

        # Construct a single figure-level legend.
        handles, labels = demand_ax.get_legend_handles_labels()

        legend_ax.legend(
            handles,
            labels,
            loc="center",
            ncols=min(3, len(labels)),
            frameon=False,
            fontsize=9,
        )

        fig.suptitle(self.name, fontsize=14)
        fig.supxlabel("Time (days)")

        return fig


@dataclass(frozen=True)
class PlotPanel:
    title: str
    ylabel: str
    quantity: Callable[
        [SimulationResult],
        NDArray[np.float64],
    ]

# DEMAND HELPERS


def demand_step_change(t: float, initial_rate: float, subsequent_rate: float, change_day: float) -> float:
    return initial_rate if t < change_day else subsequent_rate


def demand_square_pulse(t: float, initial_rate: float, pulse_rate: float, pulse_start_day: float, pulse_end_day: float) -> float:
    return initial_rate if t < pulse_start_day or t >= pulse_end_day else pulse_rate


def demand_sine_wave(t: float, initial_rate: float, amplitude: float, period: float):
    if amplitude > initial_rate:
        raise ValueError(
            f"Sine wave with baseline {initial_rate} and amplitude {amplitude} will produce negative demand")

    return initial_rate + amplitude * sin(2 * pi * t / period)


def main():
    demand_step = Experiment.compare_perception_regimes(
        "Comparison of demand perception regimes: step change",
        Scenario(
            "Perfect information",
            100,
            10,
            5,
            lambda t: demand_step_change(t, 10, 15, 20),
        ),
        4.0
    )

    demand_pulse_short = Experiment.compare_perception_regimes(
        "Comparison of demand perception regimes: short square pulse",
        Scenario(
            "Perfect information",
            100,
            10,
            5,
            lambda t: demand_square_pulse(t, 10, 20, 20, 26),
        ),
        4.0
    )

    demand_pulse_long = Experiment.compare_perception_regimes(
        "Comparison of demand perception regimes: long square pulse",
        Scenario(
            "Perfect information",
            100,
            10,
            5,
            lambda t: demand_square_pulse(t, 10, 20, 20, 41),
        ),
        4.0
    )

    experiments = [
        demand_step,
        demand_pulse_short,
        demand_pulse_long,
    ]

    for e in experiments:
        e.plot()

    plt.show()


if __name__ == "__main__":
    main()
