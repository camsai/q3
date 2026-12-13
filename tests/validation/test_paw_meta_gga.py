"""
A meta-GGA with PAW datasets: r2SCAN on diamond.

No reference code runs here. Quantum ESPRESSO, the reference for Q3's PAW with
LDA and GGA functionals and for its meta-GGAs with norm-conserving
pseudopotentials, does not combine the two, so the checks are the ones that
need no second code:

  * the force on a displaced atom against a central difference of the total
    energy, which ties every term of the force to the energy it should be the
    derivative of -- the plane-wave τ term of the Hamiltonian, the τ part of
    the one-center D, and the force of the pseudized core τ among them;
  * the equilibrium lattice constant against a published PAW value, which ties
    the energy to physics;
  * a stored total energy, which only guards the first two against drifting
    unnoticed;
  * two runs that must agree with each other: two spin channels on a solid
    with no moment against the unpolarized run, and a non-self-consistent pass
    against the SCF whose checkpoint it reads;
  * the refusals: an ultrasoft dataset, alone and beside a PAW one, and a PAW
    dataset whose file does not tabulate its core orbitals.

Run:
    .venv/bin/pytest tests/validation/test_paw_meta_gga.py -v --q3-bin ./build/q3
"""

import math
import re
from functools import reduce

import numpy as np
import pytest

from helpers import (
    BOHR_RADIUS_ANGSTROM,
    EXAMPLES_DIRECTORY,
    apply_config_overlay,
    atomic_forces,
    deep_merge,
    eigenvalues_ry,
    evaluated_kpoints,
    kpoint_weights,
    load_results_json,
    run_overlay_and_read_energy,
    run_q3,
    run_q3_and_load_results,
)

DIAMOND_PAW_INPUT = EXAMPLES_DIRECTORY / "total_energy--insulator--diamond" / "paw.yml"
DIAMOND_PREFIX = "c_paw"
SILICON_ULTRASOFT_INPUT = EXAMPLES_DIRECTORY / "total_energy--semiconductor--silicon" / "us.yml"
CARBON_PAW_DATASET = EXAMPLES_DIRECTORY / "data" / "pseudopotentials" / "paw" / "C.upf"
COPPER_ULTRASOFT_DATASET = (
    EXAMPLES_DIRECTORY / "data" / "pseudopotentials" / "us" / "cu_pbe_v1.2.uspp.F.UPF"
)

# The committed diamond.json: primitive FCC, a = 2.5220 Å, conventional 3.5667 Å.
PRIMITIVE_LENGTH_ANGSTROM = 2.522005513439753

R2SCAN = {"model": {"functional": "r2scan"}}
SHIFTED_2X2X2 = {
    "method": {
        "scf": {
            "convergence_threshold": 1.0e-10,
            "kgrid": {"dimensions": [2, 2, 2], "shifts": [1, 1, 1]},
        }
    }
}
NO_DERIVATIVES = {"control": {"compute_forces": False, "compute_stress": False}}

TOTAL_ENERGY_RYDBERG = -36.973808840
"""
Q3's own value for the example cell on the shifted 2x2x2 mesh at 60/480 Ry, taken
when the forces and the lattice constant below were first verified. Not a reference:
it holds the result where it was when those checks passed.
"""
TOTAL_ENERGY_TOLERANCE_RYDBERG = 2e-7

PUBLISHED_LATTICE_CONSTANT_ANGSTROM = 3.558
"""
r2SCAN, diamond, PAW datasets: Haxhijaj, Riemelmoser and Pasquarello, Phys. Rev. B
113, 104105 (2026), Table 1 (their PBE value is 3.571 Å, where Q3 gives 3.569 Å with
this dataset).
"""
LATTICE_CONSTANT_TOLERANCE_ANGSTROM = 0.005
"""
Measured: 3.5566 Å on a 4x4x4 mesh with six volumes and a Birch-Murnaghan fit, 3.5559 Å
on the 2x2x2 mesh with the five volumes and the cubic used here; 1.4 and 2.1 mÅ from the
published value (PBE gives 3.5691 and 3.5686 Å the same two ways). The tolerance leaves
room for the dataset, which is not the one the published value was computed with.
"""

FORCE_TOLERANCE_RYDBERG_PER_BOHR = 5e-5
"""
The central difference's own error, which is all that is left: 7.1e-5 at a step of
0.004 of the lattice vector and 1.8e-5 at the 0.002 used here, a factor of four for a
factor of two as a second-order error must be, and 3e-7 once extrapolated.
"""

SPIN_CHANNEL_TOLERANCE_RYDBERG = 1e-8
"""
Measured: 3e-12 Ry between the unpolarized run and the one below, which starts with a
moment the SCF then removes, and 6e-13 Ry when it starts with none; PBE gives 4e-13 Ry
both ways. The tolerance is what two runs converged to 1e-11 can be held to.
"""

EIGENVALUE_TOLERANCE_RYDBERG = 2e-6
"""
Measured: 7.5e-8 Ry over the four occupied bands and 4.5e-7 Ry over all eight, at both
k-points; PBE gives 1.1e-7 and 4.0e-7 Ry. That is how far the SCF's last diagonalization
is from the eigenvalues of its own converged potential, not a property of the functional.
"""


def diamond_material(primitive_length_angstrom, second_atom=(0.25, 0.25, 0.25)):
    """Two carbon atoms on a primitive FCC cell, the second at `second_atom` (crystal)."""
    return {
        "lattice": {
            "type": "FCC",
            "a": primitive_length_angstrom,
            "units": {"length": "angstrom", "angle": "degree"},
        },
        "basis": {
            "elements": [{"id": 0, "value": "C"}, {"id": 1, "value": "C"}],
            "coordinates": [
                {"id": 0, "value": [0.0, 0.0, 0.0]},
                {"id": 1, "value": list(second_atom)},
            ],
        },
    }


def merge(*overlays):
    """The input overlays merged into one, a later one winning over an earlier (deep_merge())."""
    return reduce(deep_merge, overlays, {})


def run_expecting_a_refusal(q3_command, base_input, overlay, run_directory):
    """Run q3 on base_input (+overlay) and return the finished process, whatever its exit code.

    run_overlay_and_read_energy() asserts a clean exit; a refusal is a run that must not have one.
    """
    merged_input = apply_config_overlay(base_input, overlay, run_directory)
    return run_q3(q3_command, merged_input, working_directory=run_directory, timeout=600)


def test_total_energy_is_where_it_was(q3_command, tmp_path):
    """The stored total energy: guards the force and lattice-constant checks against drift."""
    energy = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        merge(R2SCAN, SHIFTED_2X2X2, NO_DERIVATIVES),
        DIAMOND_PREFIX,
        tmp_path,
    )
    assert abs(energy - TOTAL_ENERGY_RYDBERG) < TOTAL_ENERGY_TOLERANCE_RYDBERG, (
        f"diamond, PAW, r2SCAN: {energy:.9f} Ry, expected {TOTAL_ENERGY_RYDBERG:.9f} Ry"
    )


def test_force_is_the_derivative_of_the_energy(q3_command, tmp_path):
    """One atom moved off its site: the force on it against (E(+h) − E(−h)) / 2h."""
    displacement, step = 0.02, 0.002  # of the first lattice vector
    no_symmetry = {"control": {"disable_symmetry": True, "use_deterministic_fft_planning": True}}
    tight = {"method": {"scf": {"convergence_threshold": 1.0e-12}}}

    def overlay(shift, forces):
        """The input with the atom moved by `shift` along the first lattice vector."""
        return merge(
            R2SCAN,
            SHIFTED_2X2X2,
            tight,
            no_symmetry,
            {"control": {"compute_forces": forces, "compute_stress": False}},
            {"material": diamond_material(PRIMITIVE_LENGTH_ANGSTROM, (0.25 + shift, 0.25, 0.25))},
        )

    center_directory = tmp_path / "center"
    run_overlay_and_read_energy(
        q3_command, DIAMOND_PAW_INPUT, overlay(displacement, True), DIAMOND_PREFIX, center_directory
    )
    results = load_results_json(center_directory / "output", DIAMOND_PREFIX)
    energy_forward = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        overlay(displacement + step, False),
        DIAMOND_PREFIX,
        tmp_path / "forward",
    )
    energy_backward = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        overlay(displacement - step, False),
        DIAMOND_PREFIX,
        tmp_path / "backward",
    )

    # The first FCC lattice vector, as Q3 lays the cell out: (a/2)(−1, 0, 1).
    direction = np.array([-1.0, 0.0, 1.0]) / math.sqrt(2.0)
    length_bohr = PRIMITIVE_LENGTH_ANGSTROM / BOHR_RADIUS_ANGSTROM
    finite_difference = -(energy_forward - energy_backward) / (2.0 * step * length_bohr)
    force = float(np.dot(np.array(atomic_forces(results)[1]), direction))

    assert abs(force) > 1e-2, "the displaced atom should feel a force"
    assert abs(force - finite_difference) < FORCE_TOLERANCE_RYDBERG_PER_BOHR, (
        f"force {force:.8f} Ry/bohr, energy derivative {finite_difference:.8f} Ry/bohr"
    )
    # Nothing was left out of these forces, so nothing is recorded as left out.
    incomplete = results.runtime_log.incomplete
    assert incomplete is None or incomplete.forces is None


def test_lattice_constant_is_the_published_one(q3_command, tmp_path):
    """Five volumes, a parabola through E(V): a meta-GGA's lattice constant, not PBE's."""
    lengths = [3.47, 3.51, 3.55, 3.59, 3.63]
    energies = []
    for index, length in enumerate(lengths):
        energies.append(
            run_overlay_and_read_energy(
                q3_command,
                DIAMOND_PAW_INPUT,
                merge(
                    R2SCAN,
                    SHIFTED_2X2X2,
                    NO_DERIVATIVES,
                    {"material": diamond_material(length / math.sqrt(2.0))},
                ),
                DIAMOND_PREFIX,
                tmp_path / f"volume_{index}",
            )
        )
    volumes = np.array(lengths) ** 3
    cubic = np.polyfit(volumes, np.array(energies), 3)
    stationary = np.roots(np.polyder(cubic))
    minimum = [
        root.real
        for root in stationary
        if abs(root.imag) < 1e-12 and volumes[0] < root.real < volumes[-1]
    ]
    assert len(minimum) == 1, f"no single minimum of E(V) within the scan: {stationary}"
    lattice_constant = minimum[0] ** (1.0 / 3.0)
    assert (
        abs(lattice_constant - PUBLISHED_LATTICE_CONSTANT_ANGSTROM)
        < LATTICE_CONSTANT_TOLERANCE_ANGSTROM
    ), f"diamond, PAW, r2SCAN: a0 = {lattice_constant:.4f} Å"


def test_two_spin_channels_give_the_unpolarized_energy(q3_command, tmp_path):
    """
    Diamond has no moment, so a run with two spin channels ends where the unpolarized one
    does. Started with a moment, it passes on the way through states whose up and down
    densities, on-site occupancies and kinetic energy densities differ.
    """
    tight = {"method": {"scf": {"convergence_threshold": 1.0e-11}}}
    two_channels = {
        "method": {"scf": {"number_of_spin_components": 2, "starting_magnetization": {"C": 0.3}}}
    }
    unpolarized = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        merge(R2SCAN, SHIFTED_2X2X2, tight, NO_DERIVATIVES),
        DIAMOND_PREFIX,
        tmp_path / "unpolarized",
    )
    polarized = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        merge(R2SCAN, SHIFTED_2X2X2, tight, NO_DERIVATIVES, two_channels),
        DIAMOND_PREFIX,
        tmp_path / "two_channels",
    )
    assert abs(polarized - unpolarized) < SPIN_CHANNEL_TOLERANCE_RYDBERG, (
        f"two spin channels: {polarized:.10f} Ry, unpolarized: {unpolarized:.10f} Ry"
    )


def test_non_self_consistent_pass_reproduces_the_scf_eigenvalues(q3_command, tmp_path):
    """
    A pass that reads the checkpoint and diagonalizes at the SCF's own k-points finds the
    SCF's eigenvalues, which it can only with the converged potential whole: the grid's
    v_τ from the checkpoint, and D's one-center term, τ part included, rebuilt from the
    checkpoint's on-site occupancies.
    """
    self_consistent = merge(
        R2SCAN, SHIFTED_2X2X2, NO_DERIVATIVES, {"method": {"scf": {"number_of_bands": 8}}}
    )
    run_overlay_and_read_energy(
        q3_command, DIAMOND_PAW_INPUT, self_consistent, DIAMOND_PREFIX, tmp_path
    )
    reference = load_results_json(tmp_path / "output", DIAMOND_PREFIX)
    reference_eigenvalues = eigenvalues_ry(reference)
    assert len(reference_eigenvalues) > 1

    # Same directory, so the pass finds the checkpoint the SCF left there.
    non_self_consistent = merge(
        self_consistent,
        {
            "control": {
                "calculation": "nscf",
                "kpoints_list": [
                    list(kpoint) + [float(weight)]
                    for kpoint, weight in zip(
                        evaluated_kpoints(reference), kpoint_weights(reference)
                    )
                ],
            }
        },
    )
    results, _ = run_q3_and_load_results(
        q3_command,
        apply_config_overlay(DIAMOND_PAW_INPUT, non_self_consistent, tmp_path),
        DIAMOND_PREFIX,
        working_directory=str(tmp_path),
        timeout=600,
    )
    passed_eigenvalues = eigenvalues_ry(results)
    assert len(passed_eigenvalues) == len(reference_eigenvalues)
    # Unpolarized: one spin channel at every k-point.
    largest_difference = max(
        abs(found - expected)
        for channels, reference_channels in zip(passed_eigenvalues, reference_eigenvalues)
        for found, expected in zip(channels[0], reference_channels[0])
    )
    assert largest_difference < EIGENVALUE_TOLERANCE_RYDBERG, (
        f"largest eigenvalue difference {largest_difference:.2e} Ry"
    )


def test_ultrasoft_dataset_is_refused_with_the_reason(q3_command, tmp_path):
    """An ultrasoft run stops with what the dataset lacks: the partial waves τ's augmentation needs."""
    result = run_expecting_a_refusal(q3_command, SILICON_ULTRASOFT_INPUT, R2SCAN, tmp_path)
    assert result.returncode != 0
    message = result.stdout + result.stderr
    assert "ultrasoft" in message
    assert "partial waves" in message


def test_ultrasoft_dataset_beside_a_paw_one_is_refused_with_its_own_reason(q3_command, tmp_path):
    """
    A PAW dataset beside an ultrasoft one runs the PAW iterator, and the ultrasoft
    dataset refuses there as in an ultrasoft run: its atom would have no augmentation
    of τ at all. The cell only has to reach the first evaluation, before any solve.
    """
    material = diamond_material(PRIMITIVE_LENGTH_ANGSTROM)
    material["basis"]["elements"][1]["value"] = "Cu"
    overlay = merge(
        R2SCAN,
        NO_DERIVATIVES,
        {
            "material": material,
            "method": {
                "pseudopotentials": {
                    "C": str(CARBON_PAW_DATASET),
                    "Cu": str(COPPER_ULTRASOFT_DATASET),
                }
            },
        },
    )
    result = run_expecting_a_refusal(q3_command, DIAMOND_PAW_INPUT, overlay, tmp_path)
    assert result.returncode != 0
    message = result.stdout + result.stderr
    assert "The dataset for Cu is ultrasoft" in message
    assert "partial waves" in message


def test_paw_dataset_without_core_orbitals_is_refused_only_when_tau_is_needed(q3_command, tmp_path):
    """The same file serves PBE as before: its core orbitals are asked for by a τ functional."""
    text = CARBON_PAW_DATASET.read_text()
    stripped, removed = re.subn(r"<PP_GIPAW .*?</PP_GIPAW>\s*", "", text, flags=re.S)
    assert removed == 1
    dataset = tmp_path / "C_without_core_orbitals.upf"
    dataset.write_text(stripped)
    with_dataset = {"method": {"pseudopotentials": {"C": str(dataset)}}}

    refused = run_expecting_a_refusal(
        q3_command,
        DIAMOND_PAW_INPUT,
        merge(R2SCAN, SHIFTED_2X2X2, NO_DERIVATIVES, with_dataset),
        tmp_path / "r2scan",
    )
    assert refused.returncode != 0
    assert "the core orbitals it tabulates (0 of them: {})" in refused.stdout + refused.stderr

    unchanged = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        merge(SHIFTED_2X2X2, NO_DERIVATIVES, with_dataset),
        DIAMOND_PREFIX,
        tmp_path / "pbe_stripped",
    )
    reference = run_overlay_and_read_energy(
        q3_command,
        DIAMOND_PAW_INPUT,
        merge(SHIFTED_2X2X2, NO_DERIVATIVES),
        DIAMOND_PREFIX,
        tmp_path / "pbe",
    )
    assert unchanged == pytest.approx(reference, abs=1e-12)
