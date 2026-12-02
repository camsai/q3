#!/usr/bin/env python3
"""Export the Slater-exchange test models the model-runtime tests load.

LDA exchange is the smallest functional whose answer is known in closed form,
which makes it the right thing to push through every model runtime: whatever
comes back can be checked against a formula rather than against another
library. The same energy is written once and exported twice, in the two
conventions Q3's runtimes read:

``slater_exchange.pt`` (TorchScript)
    ``forward(features: Dict[str, Tensor]) -> Tensor`` returns the energy in
    Hartree. The runtime differentiates it itself.

``slater_exchange.onnx`` (ONNX)
    Inputs ``density`` and ``lattice_vectors``; outputs ``energy`` and
    ``density_gradient``. ONNX Runtime does not differentiate, so the gradient
    is part of the exported graph.

The features are those of ``UniformGridExchangeCorrelationFeatureBuilder``:
``density`` of shape (spin channels, d1, d2, d3) in electrons per bohr^3 and
``lattice_vectors`` of shape (3, 3) in bohr, both float64.

    E = C * w * sum_s sum_i |n * rho_s(i)|^(4/3) / n,   C = -(3/4) (3/pi)^(1/3)

with n the number of spin channels (the exact spin scaling of exchange) and w
the volume of one grid point.

Two things here look roundabout and are deliberate, because the TorchScript-based
ONNX exporter turns double precision into single without saying so:

* Every intermediate is kept at least one-dimensional. A zero-dimensional double
  tensor (``lattice[0][1]``, or a ``sum()`` over everything) is treated as a
  Python scalar and cast to float32, which costs seven digits of the energy.
* Counts are taken by summing ones rather than from ``tensor.shape``, whose
  integers pull the arithmetic they meet into single precision the same way.

The cell volume is a written-out triple product for a third reason: ONNX Runtime
1.32 has no double-precision kernel for the ``Det`` operator and refuses to load
a graph that contains one.

Run it from a virtual environment that has ``torch`` and ``onnx`` to regenerate
the two files next to this script::

    python export_slater_exchange_models.py
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

FIXTURE_DIRECTORY = Path(__file__).resolve().parent
EXCHANGE_PREFACTOR = -0.75 * (3.0 / math.pi) ** (1.0 / 3.0)


def count(tensor: torch.Tensor) -> torch.Tensor:
    """Return the number of elements of ``tensor`` as a one-element tensor of its dtype."""
    return torch.sum(torch.ones_like(tensor).reshape(-1), dim=0, keepdim=True)


def grid_point_volume(density: torch.Tensor, lattice_vectors: torch.Tensor) -> torch.Tensor:
    """Return the volume of one grid point, |a1 . (a2 x a3)| / points, as a one-element tensor."""
    forward = torch.tensor([1, 2, 0])
    backward = torch.tensor([2, 0, 1])
    second = lattice_vectors[1]
    third = lattice_vectors[2]
    cross_product = second[forward] * third[backward] - second[backward] * third[forward]
    triple_product = torch.sum(lattice_vectors[0] * cross_product, dim=0, keepdim=True)
    return torch.abs(triple_product) / count(density[0])


def slater_exchange_energy(
    density: torch.Tensor, lattice_vectors: torch.Tensor, prefactor: float
) -> torch.Tensor:
    """Return the LDA exchange energy in Hartree, as a one-element tensor."""
    number_of_spin_components = count(density[:, 0, 0, 0])
    scaled_density = torch.abs(number_of_spin_components * density.reshape(-1))
    energy_per_point = torch.pow(scaled_density, 4.0 / 3.0) / number_of_spin_components
    total = torch.sum(energy_per_point, dim=0, keepdim=True)
    return prefactor * grid_point_volume(density, lattice_vectors) * total


class SlaterExchangeEnergy(torch.nn.Module):
    """The TorchScript convention: named features in, energy out."""

    def __init__(self) -> None:
        """Hold the exchange prefactor as a module constant, which TorchScript can read."""
        super().__init__()
        self.prefactor = EXCHANGE_PREFACTOR

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the energy for the ``density`` and ``lattice_vectors`` features."""
        return slater_exchange_energy(
            features["density"], features["lattice_vectors"], self.prefactor
        )


class SlaterExchangeEnergyAndGradient(torch.nn.Module):
    """The ONNX convention: the energy and its density gradient, both as outputs."""

    def __init__(self) -> None:
        """Hold the exchange prefactor as a module constant."""
        super().__init__()
        self.prefactor = EXCHANGE_PREFACTOR

    def forward(
        self, density: torch.Tensor, lattice_vectors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the energy and its gradient with respect to ``density``."""
        energy = slater_exchange_energy(density, lattice_vectors, self.prefactor)
        scaled_density = count(density[:, 0, 0, 0]) * density
        gradient = (
            self.prefactor
            * (4.0 / 3.0)
            * grid_point_volume(density, lattice_vectors)
            * torch.sign(scaled_density)
            * torch.pow(torch.abs(scaled_density), 1.0 / 3.0)
        )
        return energy, gradient


class SinglePrecisionSlaterExchange(SlaterExchangeEnergyAndGradient):
    """The ONNX model with its outputs narrowed to float32, which a runtime must refuse."""

    def forward(
        self, density: torch.Tensor, lattice_vectors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the energy and gradient in single precision."""
        energy, gradient = super().forward(density, lattice_vectors)
        return energy.to(torch.float32), gradient.to(torch.float32)


def export_onnx(module: torch.nn.Module, file_name: str) -> None:
    """Export ``module`` with the input and output names the ONNX runtime reads."""
    example_density = torch.rand(1, 2, 3, 4, dtype=torch.float64) + 0.1
    example_lattice = torch.eye(3, dtype=torch.float64) * 5.0
    torch.onnx.export(
        module,
        (example_density, example_lattice),
        str(FIXTURE_DIRECTORY / file_name),
        input_names=["density", "lattice_vectors"],
        output_names=["energy", "density_gradient"],
        dynamic_axes={
            "density": {0: "spin", 1: "d1", 2: "d2", 3: "d3"},
            "density_gradient": {0: "spin", 1: "d1", 2: "d2", 3: "d3"},
        },
        dynamo=False,
    )


def main() -> None:
    """Write the model files next to this script."""
    torch.jit.script(SlaterExchangeEnergy()).save(str(FIXTURE_DIRECTORY / "slater_exchange.pt"))
    export_onnx(SlaterExchangeEnergyAndGradient(), "slater_exchange.onnx")
    export_onnx(SinglePrecisionSlaterExchange(), "slater_exchange_single_precision.onnx")


if __name__ == "__main__":
    main()
