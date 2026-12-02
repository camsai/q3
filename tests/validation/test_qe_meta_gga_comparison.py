"""
Validation: LibXC meta-GGAs against Quantum ESPRESSO built with the same LibXC.

Two-atom silicon with r2SCAN, TPSS and SCAN: 48/192 Ry, eight bands, converged to
1e-11 in both codes, which both read τ from the orbitals, apply its derivative in the
Hamiltonian as −½∇·(v_τ∇ψ) and take ∫v_τ τ out of the band energy. pw.x is given the
functional in its LibXC form ('XC-000I-000I-000I-000I-497L-498L' for r2SCAN), so the
two evaluate the same LibXC routines. Compared: the total energy, every eigenvalue at
every k-point Q3 keeps (each matched to the pw.x k-point whose bands are closest), and
the band gap.

Three choices make the comparison exact rather than approximate; each was measured:

-   **pw.x runs without symmetry** (``nosym``). With symmetry, pw.x's meta-GGA energy
    is 1.69 mRy away from its own full-mesh energy on a Γ-centred mesh, where the two
    must coincide (PBE: 1e-9 Ry); Q3's symmetry-reduced run agrees with both full-mesh
    runs to 5e-9 Ry. The reference is therefore pw.x's full mesh.
-   **The mesh is Γ-centred**, 3×3×3, which the point group maps onto itself, so
    Q3's symmetry-reduced run and pw.x's full mesh sample the same k-points. A shifted
    2×2×2 mesh is not closed under the group: there even PBE moves by 0.49 mRy between
    the two, in both codes.
-   **The dataset has no core correction** (``Si.pz-vbc.UPF``). The two codes give the
    core charge of a nonlinear core correction different kinetic energy densities:
    Q3 its von Weizsäcker share (``PlanewaveExchangeCorrelationEvaluation``), pw.x
    one consistent with none (it warns "nonlinear core correction is not consistent
    with meta-GGA"). On the ONCV dataset ``Si.upf``, which has a core correction, the
    two differ by 17 mRy (r2SCAN) and 20 mRy (SCAN), and pw.x's TPSS does not converge;
    see FUNCTIONALITY.md §1.3.

Q3 runs on the exact wavefunction grid; its default reduced grid moves these
energies by about 1e-7 Ry.

Run:
    pytest tests/validation/test_qe_meta_gga_comparison.py -v --q3-bin ./build/q3
"""

import re
import subprocess
from pathlib import Path

import pytest

from helpers import (
    EXAMPLES_DIRECTORY,
    QE_PW,
    apply_config_overlay,
    generate_qe_input,
    load_results_json,
    requires_qe,
    run_q3,
)

RYDBERG_IN_ELECTRONVOLT = 13.605693122994

# QE's LibXC form of each meta-GGA: (exchange, correlation) LibXC ids.
LIBXC_IDS = {"r2scan": (497, 498), "tpss": (202, 231), "scan": (263, 267)}

DATASET = "Si.pz-vbc.UPF"
WAVEFUNCTION_CUTOFF_RYDBERG = 48.0
DENSITY_CUTOFF_RYDBERG = 192.0
KPOINT_MESH = [3, 3, 3]
KPOINT_SHIFT = [0, 0, 0]
CONVERGENCE_THRESHOLD_RYDBERG = 1e-11

# Measured on 2026-12-01 against pw.x 7.6 with LibXC 7.0.0 (|ΔE|, max |Δε|, |Δgap|, in
# mRy): r2SCAN < 1e-5, 0.0033, 0.0002; TPSS < 1e-5, 0.0084, 0.0018; SCAN < 1e-5,
# 0.0037, 0.0030. pw.x prints eigenvalues to 1e-4 eV, 0.0037 mRy either side.
ENERGY_TOLERANCE_MILLI_RYDBERG = 1e-3
EIGENVALUE_TOLERANCE_MILLI_RYDBERG = 0.02
GAP_TOLERANCE_MILLI_RYDBERG = 0.01


def run_quantum_espresso(functional, output_directory):
    """Run pw.x on the full mesh; return the total energy, eigenvalues and band edges, in Ry."""
    exchange, correlation = LIBXC_IDS[functional]
    input_path = Path(
        generate_qe_input(
            case_name=f"si_{functional}",
            material_name="silicon",
            pp_type="nc",
            pp_filename=DATASET,
            ecutwfc=WAVEFUNCTION_CUTOFF_RYDBERG,
            ecutrho=DENSITY_CUTOFF_RYDBERG,
            kgrid=KPOINT_MESH,
            kshift=KPOINT_SHIFT,
            number_of_bands=8,
            output_directory=str(output_directory),
            convergence_threshold=CONVERGENCE_THRESHOLD_RYDBERG,
            input_dft=f"XC-000I-000I-000I-000I-{exchange:03d}L-{correlation:03d}L",
        )
    )
    # Without symmetry; see the module docstring.
    input_path.write_text(
        input_path.read_text().replace("&SYSTEM\n", "&SYSTEM\n  nosym = .true.\n")
    )
    result = subprocess.run(
        [QE_PW, "-in", str(input_path)], capture_output=True, text=True, timeout=900
    )
    output = result.stdout
    energies = [
        float(line.split("=")[1].split("Ry")[0])
        for line in output.splitlines()
        if line.strip().startswith("!") and "total energy" in line
    ]
    assert energies, f"pw.x did not converge:\n{output[-2000:]}\n{result.stderr[-500:]}"
    blocks = re.findall(r"k =[^\n]*bands \(ev\):\s*\n\s*\n(.*?)\n\s*\n", output, re.S)
    eigenvalues = [
        [float(value) / RYDBERG_IN_ELECTRONVOLT for value in re.findall(r"-?\d+\.\d+", block)]
        for block in blocks
    ]
    edges = re.search(r"highest occupied, lowest unoccupied level \(ev\):\s+(\S+)\s+(\S+)", output)
    return {
        "energy": energies[-1],
        "eigenvalues": eigenvalues,
        "valence_maximum": float(edges.group(1)) / RYDBERG_IN_ELECTRONVOLT,
        "conduction_minimum": float(edges.group(2)) / RYDBERG_IN_ELECTRONVOLT,
    }


def run_q3_meta_gga(q3_command, functional, run_directory):
    """Run Q3 on the silicon example with `functional`; the same quantities, in Ry."""
    overlay = {
        "model": {"functional": functional},
        "method": {
            "cutoffs": {
                "wavefunction": WAVEFUNCTION_CUTOFF_RYDBERG,
                "density": DENSITY_CUTOFF_RYDBERG,
            },
            "pseudopotentials": {
                "Si": str(EXAMPLES_DIRECTORY / "data" / "pseudopotentials" / "nc" / DATASET)
            },
            "scf": {
                "convergence_threshold": CONVERGENCE_THRESHOLD_RYDBERG,
                "kgrid": {"dimensions": KPOINT_MESH, "shifts": KPOINT_SHIFT},
            },
        },
        "control": {"prefix": "si_meta_gga", "use_exact_wavefunction_grid": True},
    }
    merged_input = apply_config_overlay(
        EXAMPLES_DIRECTORY / "total_energy--semiconductor--silicon" / "nc.yml",
        overlay,
        run_directory,
    )
    result = run_q3(q3_command, merged_input, working_directory=run_directory, timeout=900)
    assert result.returncode == 0, f"Q3 failed:\n{result.stdout[-3000:]}\n{result.stderr}"
    properties = load_results_json(run_directory / "output", "si_meta_gga").properties
    return {
        "energy": properties.total_energy.value,
        "eigenvalues": [
            list(kpoint.eigenvalues[0].energies)
            for kpoint in properties.eigenvalues_at_kpoints.values
        ],
        "valence_maximum": properties.band_edge_valence_max.value,
        "conduction_minimum": properties.band_edge_conduction_min.value,
    }


def largest_difference(left, right):
    return max(abs(a - b) for a, b in zip(left, right))


@requires_qe
@pytest.mark.parametrize("functional", ["r2scan", "tpss", "scan"])
def test_qe_meta_gga_comparison(q3_command, functional, tmp_path):
    """Q3 and pw.x agree on a LibXC meta-GGA's energy, eigenvalues and band gap."""
    q3 = run_q3_meta_gga(q3_command, functional, tmp_path / "q3")
    reference = run_quantum_espresso(functional, tmp_path / "qe")

    energy_difference = 1000 * abs(q3["energy"] - reference["energy"])
    eigenvalue_difference = 1000 * max(
        min(largest_difference(bands, candidate) for candidate in reference["eigenvalues"])
        for bands in q3["eigenvalues"]
    )
    q3_gap = q3["conduction_minimum"] - q3["valence_maximum"]
    reference_gap = reference["conduction_minimum"] - reference["valence_maximum"]
    gap_difference = 1000 * abs(q3_gap - reference_gap)
    print(
        f"\n  {functional}: E Q3 = {q3['energy']:.10f} Ry, pw.x = {reference['energy']:.10f} Ry, "
        f"|dE| = {energy_difference:.6f} mRy; max |d eps| = {eigenvalue_difference:.4f} mRy; "
        f"gap Q3 = {q3_gap * RYDBERG_IN_ELECTRONVOLT:.4f} eV, pw.x = "
        f"{reference_gap * RYDBERG_IN_ELECTRONVOLT:.4f} eV, |d gap| = {gap_difference:.4f} mRy"
    )
    assert energy_difference < ENERGY_TOLERANCE_MILLI_RYDBERG
    assert eigenvalue_difference < EIGENVALUE_TOLERANCE_MILLI_RYDBERG
    assert gap_difference < GAP_TOLERANCE_MILLI_RYDBERG
