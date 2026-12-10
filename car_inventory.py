import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

INITIAL_INVENTORY = 100
INITIAL_DEMAND_RATE = 10
SUBSEQUENT_DEMAND_RATE = 15
DEMAND_CHANGE_DAY = 20
DESIRED_INV_COVERAGE_DAYS = 10
INV_ADJUSTMENT_TIME_DAYS = 5
MODEL_DAYS = 100


def demand(t: float) -> float:
    return INITIAL_DEMAND_RATE if t < DEMAND_CHANGE_DAY else SUBSEQUENT_DEMAND_RATE


def sold(t: float, I: float) -> float:
    return demand(t)


def ordered(t: float, I: float) -> float:
    """
    Proprietor knows demand at time t. She orders enough
    to fill the demand, as well as enough to make up present
    shortfall over a period of INV_ADJUSTMENT_TIME_DAYS.
    """
    desired_inv = demand(t) * DESIRED_INV_COVERAGE_DAYS
    shortfall_makeup = (desired_inv - I) / INV_ADJUSTMENT_TIME_DAYS
    return max(demand(t) + shortfall_makeup, 0)


def deriv(t: float, I: float) -> float:
    """The rate of change of inventory

    Equal to ordered - sold
    """
    return ordered(t, I) - sold(t, I)


def plot_results(ode_sol):
    _, ax = plt.subplots()
    ax.plot(ode_sol.t, ode_sol.y[0])
    ax.grid(True)
    ax.set_title("Car inventory over time")
    ax.set_xlabel("Time (days)")
    ax.set_ybound(lower=0)
    ax.set_ylabel("Cars")
    plt.show()


def main():
    t_points = np.linspace(0, MODEL_DAYS, MODEL_DAYS * 10)
    ode_sol = solve_ivp(
        deriv,
        (t_points.min(), t_points.max()),
        [INITIAL_INVENTORY],
        t_eval=t_points,
        rtol=1e-8,
        atol=1e-10,
        max_step=0.5,
    )

    if ode_sol.success:
        plot_results(ode_sol)
    else:
        print("Solver failed")

    return


if __name__ == "__main__":
    main()
