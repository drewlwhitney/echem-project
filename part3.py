from math import exp

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import optimize

import part2
from common import C25, FARADAY, GASSY, currents, figure_dir
from part2 import standard_state_potential as STANDARD_STATE_POTENTIAL

# these numbers seem high, but I got them from a paper
BETA = 0.5
I0_HYDROGEN = 0.01  # A/cm^2
I0_OXYGEN = 2.5e-6  # A/cm^2


def anode_butler_volmer(overpotential: float) -> float:
    return I0_HYDROGEN * (
        exp(-BETA * 2 * FARADAY * overpotential / (GASSY * C25))
        - exp(BETA * 2 * FARADAY * overpotential / (GASSY * C25))
    )


def cathode_butler_volmer(overpotential: float) -> float:
    return I0_OXYGEN * (
        exp(-BETA * 4 * FARADAY * overpotential / (GASSY * C25))
        - exp((1 - BETA) * 4 * FARADAY * overpotential / (GASSY * C25))
    )


anode_overpotentials = np.vectorize(
    lambda current: (
        optimize.root_scalar(
            lambda v: anode_butler_volmer(v) - (-current),
            bracket=(0, STANDARD_STATE_POTENTIAL),
        ).root
    )
)(currents)

cathode_overpotentials = np.vectorize(
    lambda current: (
        optimize.root_scalar(
            lambda v: cathode_butler_volmer(v) - (-current),
            bracket=(0, STANDARD_STATE_POTENTIAL),
        ).root
    )
)(currents)

kinetics_voltages = (
    STANDARD_STATE_POTENTIAL - cathode_overpotentials - anode_overpotentials
)


def plot() -> tuple[Figure, Axes]:
    figure, axis = part2.plot()

    # kinetics
    axis.plot(
        currents * 1000,  # A -> mA
        kinetics_voltages,
        label="Kinetics",
    )

    # update legend
    axis.legend()

    return figure, axis


def main():
    figure, _ = plot()
    figure.savefig(figure_dir.joinpath("data-and-OCV-and-kinetics.svg"))
    plt.show()


if __name__ == "__main__":
    main()
