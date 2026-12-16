from math import exp, log as ln

import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize

import part3
from common import C25, FARADAY, GASSY, currents, figure_dir
from part2 import standard_state_potential as STANDARD_STATE_POTENTIAL
from part3 import kinetics_voltages as KINETIC_VOLTAGES

DIFFUSION_HYDROGEN = 1.309e-4  # m^2/s
DIFFUSION_OXYGEN = 0.215e-4  # m^2/s

POROSITY = 0.77
THICKNESS = 0.25e-3  # meters

effective_diffusion_hydrogen = DIFFUSION_HYDROGEN * POROSITY**1.5
print(f"D_H2 = {effective_diffusion_hydrogen:e}")
effective_diffusion_oxygen = DIFFUSION_OXYGEN * POROSITY**1.5
print(f"D_O2 = {effective_diffusion_oxygen:e}")

pure_concentration = 101325 / (GASSY * C25)
print(f"Ck° = {pure_concentration:.2f} mol/m^3")

ilim_h2 = (
    2
    * FARADAY
    / 1
    * effective_diffusion_hydrogen
    * pure_concentration
    / THICKNESS
)
print(f"Ilim_H2 = {ilim_h2:e}")

ilim_o2 = (
    2
    * FARADAY
    / (1 / 2)
    * effective_diffusion_oxygen
    * pure_concentration
    / THICKNESS
)
print(f"Ilim_O2 = {ilim_o2:e}")


def nernst_term(current_density: float) -> float:
    current_density = current_density * 10000  # cm^2 -> m^2
    return (
        GASSY
        * C25
        / (2 * FARADAY)
        * ln(
            (1 - current_density / ilim_o2) ** (-1 / 2)
            * (1 - current_density / ilim_h2) ** (-1)
        )
    )


voltages_with_transport_losses = KINETIC_VOLTAGES - np.vectorize(nernst_term)(
    currents
)
figure, axis = part3.plot()
axis.plot(
    currents * 1000,  # A -> mA
    voltages_with_transport_losses,
    label="Transport",
)
# update legend
axis.legend()
figure.savefig(
    figure_dir.joinpath("data-and-OCV-and-kinetics-and-transport.svg")
)

# DOCS: the Springer paper has an equation that you can use with λ=16 and T=25
# to calculate this value for Ohms. λ=16 comes from Dr. DeCaluwe
# https://iopscience.iop.org/article/10.1149/1.2085971
# you can use a better catalyst/more catalyst to solve the kinetics problem

LAMBDA = 16
sig30 = 0.005139 * LAMBDA - 0.00326
conductivity = exp(1268 * (1 / 303 - 1 / (273 + 25))) * sig30
print(f"σ = {conductivity:.3f}")
resistance = 1 / conductivity * (THICKNESS * 100)  # m -> cm
print(f"Resistance = {resistance:.3f}")

voltages_with_ohmic_losses = voltages_with_transport_losses - currents * (
    resistance
)
axis.plot(
    currents * 1000,  # A -> mA
    voltages_with_ohmic_losses,
    label="Ohmic",
)

# update legend
axis.legend()

figure.savefig(
    figure_dir.joinpath("data-and-OCV-and-kinetics-and-transport-and-ohmic.svg")
)

plt.show()
