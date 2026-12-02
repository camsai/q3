"""
Validation: PAW mixes its on-site occupations with the density (self-validated).

rho_ij, the occupations the PAW one-centre terms are built from, is a second
self-consistent quantity: it is recomputed from the bands every iteration and
fed back through D. It used to be damped outside the density mixer, at a fixed
0.4 per iteration; it is now part of the state the Broyden mixer extrapolates,
and the energy carries the first-order term that pulls the one-centre energy
from the mixed occupations back to the output ones. Three consequences are
checked here, each against Q3 itself:

1. The reported total energy is second order in the SCF residual: diamond PAW
   stopped at its committed threshold lands within 1e-8 Ry of the same run
   taken to 1e-12.

2. Copper's stiff channel stays stable. The PseudoDojo dataset's second p
   channel gives a one-centre D of ~217 Ry, and fed straight back its loop
   oscillates between two states +/-212 Ry apart -- the reason damping was
   introduced. Mixed with the density at mixing beta 0.3 it converges well
   inside the count the damping took, so a regression to damping-like
   convergence fails the budget as surely as the oscillation would.

3. The exit condition is visible: every iteration that has occupations to
   compare prints the occupancy residual beside dr2, and the last one printed
   is below the convergence threshold.

Run:
    .venv/bin/pytest tests/validation/test_paw_occupation_mixing.py -v --q3-bin ./build/q3
"""

import re

from helpers import (
    EXAMPLES_DIRECTORY,
    apply_config_overlay,
    load_results_json,
    run_q3,
)

DIAMOND_PAW = EXAMPLES_DIRECTORY / "total_energy--insulator--diamond" / "paw.yml"
COPPER_PAW = EXAMPLES_DIRECTORY / "total_energy--metal--copper" / "paw.yml"

SECOND_ORDER_ENERGY_TOLERANCE_RYDBERG = 1.0e-8
"""
Thirty times below the first-order shift damped occupations left at the
committed threshold before the one-centre SCF correction existed (3.1e-7 Ry).
"""

COPPER_ITERATION_BUDGET = 26
"""
Mixed: see KNOWN-ISSUES.md, "PAW on-site occupancies are mixed with the
density", for the counts over cells 2% apart. Damped: 33 to 38.
"""

OCCUPANCY_RESIDUAL_PATTERN = re.compile(r"dr2 = ([0-9.eE+-]+)\s+occupancy residual = ([0-9.eE+-]+)")


def _run(q3_command, base_input, overlay, run_directory, prefix):
    deterministic = {"control": {"use_deterministic_fft_planning": True}}
    run_directory.mkdir(parents=True, exist_ok=True)
    input_path = apply_config_overlay(base_input, {**overlay, **deterministic}, run_directory)
    completed = run_q3(
        q3_command + ["--log-level", "info"], input_path, working_directory=str(run_directory)
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return load_results_json(run_directory / "output", prefix), completed.stdout


def test_paw_energy_at_the_committed_threshold_is_second_order(q3_command, tmp_path):
    committed, _ = _run(q3_command, DIAMOND_PAW, {}, tmp_path / "committed", "c_paw")
    tight, _ = _run(
        q3_command,
        DIAMOND_PAW,
        {"method": {"scf": {"convergence_threshold": 1.0e-12}}},
        tmp_path / "tight",
        "c_paw",
    )
    assert committed.runtime_log.converged and tight.runtime_log.converged
    difference = abs(committed.properties.total_energy.value - tight.properties.total_energy.value)
    assert difference < SECOND_ORDER_ENERGY_TOLERANCE_RYDBERG, (
        f"diamond PAW at its committed threshold is {difference:.3e} Ry from its 1e-12 "
        "energy: the one-centre energy is first order in the occupation residual again"
    )


def test_copper_stiff_channel_converges_at_mixing_beta_point_three(q3_command, tmp_path):
    threshold = 1.0e-10
    results, standard_output = _run(
        q3_command,
        COPPER_PAW,
        {"method": {"scf": {"convergence_threshold": threshold, "mixing": {"beta": 0.3}}}},
        tmp_path,
        "cu_paw",
    )
    assert results.runtime_log.converged, "copper PAW did not converge at mixing beta 0.3"
    iterations = results.runtime_log.self_consistent_field_iterations
    assert iterations <= COPPER_ITERATION_BUDGET, (
        f"copper PAW took {iterations} iterations at mixing beta 0.3 (budget "
        f"{COPPER_ITERATION_BUDGET}); the on-site occupations are no longer being "
        "extrapolated with the density"
    )

    reported = OCCUPANCY_RESIDUAL_PATTERN.findall(standard_output)
    assert len(reported) >= iterations - 2, (
        f"only {len(reported)} of {iterations} iteration lines report the occupancy "
        "residual beside dr2"
    )
    final_density_residual, final_occupancy_residual = (float(value) for value in reported[-1])
    assert final_density_residual < threshold and final_occupancy_residual < threshold, (
        "the run stopped with a residual above its threshold: dr2 "
        f"{final_density_residual:.2e}, occupancy residual {final_occupancy_residual:.2e}"
    )
