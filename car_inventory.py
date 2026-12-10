import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

INITIAL_INVENTORY = 100
ORDER_RATE = 5
SALES_RATE = 10


def deriv(t: float, I: float) -> float:
    return ORDER_RATE - SALES_RATE if I > 0 else 0


def plot_results(ode_sol):
    _, ax = plt.subplots()
    ax.plot(ode_sol.t, ode_sol.y[0])
    ax.grid(True)
    ax.set_title("Car inventory over time")
    ax.set_xlabel("Time (weeks)")
    ax.set_ylabel("Cars")
    plt.show()


def main():
    t_points = np.linspace(0, 100, 500)
    ode_sol = solve_ivp(
        deriv,
        (t_points.min(), t_points.max()),
        [INITIAL_INVENTORY],
        t_eval=t_points,
    )

    if ode_sol.success:
        plot_results(ode_sol)
    else:
        print("Solver failed")

    return


if __name__ == "__main__":
    main()
