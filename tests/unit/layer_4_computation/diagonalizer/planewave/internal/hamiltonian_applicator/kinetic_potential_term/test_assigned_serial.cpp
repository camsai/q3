#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/accumulator.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using namespace q3::test_support;

namespace {

/// The term for `kinetic_potential`, prepared for one k-point of `silicon`.
SerialAssignedPlanewaveKineticPotentialTerm prepared_term(const ConvergedSilicon& silicon,
                                                          std::vector<Real> kinetic_potential,
                                                          int kpoint_index) {
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    SerialAssignedPlanewaveKineticPotentialTerm term(
        silicon.crystal_structure, basis, silicon.kpoint_grid, std::move(kinetic_potential));
    term.prepare_kpoint(kpoint_index,
                        basis.number_of_plane_waves_by_kpoint_index(kpoint_index),
                        basis.g_vector_indices_by_kpoint_index(kpoint_index));
    return term;
}

/**
 * With v_τ = 1 everywhere the term is −½∇², the kinetic operator in Hartree:
 * on a plane wave it multiplies by ½|k+G|², half of Q3's Rydberg kinetic
 * factor, exactly.
 */
void expect_unit_potential_is_the_kinetic_operator(int mesh) {
    const ConvergedSilicon silicon(mesh);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const PlanewaveKohnShamQuantumSystem& quantum_system = silicon.planewave().quantum_system();
    const int grid_points = basis.fft_rho().total_grid_points();

    for (int kpoint_index = 0; kpoint_index < silicon.kpoint_grid.number_of_kpoints();
         ++kpoint_index) {
        const auto term = prepared_term(silicon, std::vector<Real>(grid_points, 1.0), kpoint_index);
        const std::vector<Real>& k_plus_g_squared =
            basis.kinetic_energy_squared_by_kpoint_index(kpoint_index);
        const Complex* coefficients = quantum_system.wavefunction_band_data(kpoint_index, 1);
        std::vector<Complex> result(k_plus_g_squared.size(), Complex(0.0, 0.0));
        term.add_to(coefficients, result.data(), 1);
        for (std::size_t plane_wave = 0; plane_wave < result.size(); ++plane_wave) {
            const Complex expected = 0.5 * k_plus_g_squared[plane_wave] * coefficients[plane_wave];
            ASSERT_NEAR(result[plane_wave].real(), expected.real(), 1e-12)
                << "mesh " << mesh << ", k-point " << kpoint_index << ", plane wave " << plane_wave;
            ASSERT_NEAR(result[plane_wave].imag(), expected.imag(), 1e-12);
        }
    }
}

TEST(SerialAssignedPlanewaveKineticPotentialTerm, UnitPotentialIsTheKineticOperatorOnAMesh) {
    expect_unit_potential_is_the_kinetic_operator(2);
}

TEST(SerialAssignedPlanewaveKineticPotentialTerm, UnitPotentialIsTheKineticOperatorAtGamma) {
    expect_unit_potential_is_the_kinetic_operator(1);
}

} // namespace

/**
 * The term is the functional derivative of ∫ v_τ τ: summed over the occupied
 * orbitals with their weights, ⟨ψ|H_τ|ψ⟩ is ∫ v_τ(r) τ(r) d³r for any v_τ, with
 * τ from the accumulator the SCF uses. A position-dependent v_τ makes this a
 * test of the product on the grid, which the unit potential is not.
 */
void expect_expectation_value_is_the_potential_times_tau(int mesh) {
    const ConvergedSilicon silicon(mesh);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const PlanewaveKohnShamQuantumSystem& quantum_system = silicon.planewave().quantum_system();
    const FFTGrid& grid = basis.fft_rho();
    const int grid_points = grid.total_grid_points();

    std::vector<Real> kinetic_potential(grid_points);
    for (int point = 0; point < grid_points; ++point) {
        const Real phase = constants::two_pi *
                           (point / (grid.grid_dimension_2() * grid.grid_dimension_3())) /
                           grid.grid_dimension_1();
        kinetic_potential[point] = 0.8 + 0.3 * std::cos(phase) + 0.1 * std::sin(3.0 * phase);
    }

    Real expectation = 0.0;
    for (int kpoint_index = 0; kpoint_index < silicon.kpoint_grid.number_of_kpoints();
         ++kpoint_index) {
        const auto term = prepared_term(silicon, kinetic_potential, kpoint_index);
        const int plane_waves = basis.number_of_plane_waves_by_kpoint_index(kpoint_index);
        for (int band_index = 0; band_index < quantum_system.number_of_bands(); ++band_index) {
            const Real occupation = quantum_system.occupation_by_kpoint_state_index_and_band_index(
                kpoint_index, band_index);
            const Complex* coefficients =
                quantum_system.wavefunction_band_data(kpoint_index, band_index);
            std::vector<Complex> result(plane_waves, Complex(0.0, 0.0));
            term.add_to(coefficients, result.data(), 1);
            /**
             * A Γ-only basis stores half the sphere: every plane wave but G = 0 counts twice,
             * and the term vanishes at G = 0.
             */
            const Real mirror_factor = basis.is_gamma_only() ? 2.0 : 1.0;
            Complex band_expectation(0.0, 0.0);
            for (int plane_wave = 0; plane_wave < plane_waves; ++plane_wave) {
                band_expectation +=
                    mirror_factor * std::conj(coefficients[plane_wave]) * result[plane_wave];
            }
            // Off Γ the sum over the whole sphere is real; the half sphere's is not, on its own.
            EXPECT_NEAR(band_expectation.imag() * (2.0 - mirror_factor), 0.0, 1e-12);
            expectation +=
                silicon.kpoint_grid[kpoint_index].weight * occupation * band_expectation.real();
        }
    }

    const PlanewaveKineticEnergyDensityAccumulator accumulator(
        basis, silicon.crystal_structure, silicon.kpoint_grid, quantum_system);
    const std::vector<std::vector<Real>> kinetic_energy_density =
        accumulator.accumulate(quantum_system.number_of_bands(), 1);
    Real integral = 0.0;
    for (int point = 0; point < grid_points; ++point) {
        integral += kinetic_potential[point] * kinetic_energy_density[0][point];
    }
    integral *= silicon.crystal_structure.cell_volume() / grid_points;

    EXPECT_GT(integral, 1.0);
    EXPECT_NEAR(expectation, integral, 1e-10 * integral) << "mesh " << mesh;
}

TEST(SerialAssignedPlanewaveKineticPotentialTerm, ExpectationValueIsThePotentialTimesTauOnAMesh) {
    expect_expectation_value_is_the_potential_times_tau(2);
}

TEST(SerialAssignedPlanewaveKineticPotentialTerm, ExpectationValueIsThePotentialTimesTauAtGamma) {
    expect_expectation_value_is_the_potential_times_tau(1);
}
