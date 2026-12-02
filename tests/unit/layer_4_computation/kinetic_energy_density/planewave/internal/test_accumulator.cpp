#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <vector>

#include "layer_4_computation/kinetic_energy_density/planewave/internal/accumulator.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/// Σ_k w_k Σ_n f_nk Σ_G |k+G|² |c|², the orbitals' kinetic energy in Rydberg.
Real orbital_kinetic_energy_rydberg(const ConvergedSilicon& silicon) {
    const PlanewaveKohnShamSCFIterator& iterator = silicon.planewave();
    const PlanewaveBasis& basis = iterator.planewave_basis();
    const PlanewaveKohnShamQuantumSystem& quantum_system = iterator.quantum_system();
    // A Γ-only basis holds half the sphere; every plane wave but G = 0 counts twice.
    const Real mirror_factor = basis.is_gamma_only() ? 2.0 : 1.0;
    Real kinetic_energy = 0.0;
    for (int kpoint_index = 0; kpoint_index < silicon.kpoint_grid.number_of_kpoints();
         ++kpoint_index) {
        const std::vector<Real>& k_plus_g_squared =
            basis.kinetic_energy_squared_by_kpoint_index(kpoint_index);
        for (int band_index = 0; band_index < quantum_system.number_of_bands(); ++band_index) {
            const Real occupation = quantum_system.occupation_by_kpoint_state_index_and_band_index(
                kpoint_index, band_index);
            const Complex* coefficients =
                quantum_system.wavefunction_band_data(kpoint_index, band_index);
            Real band_kinetic_energy = 0.0;
            for (std::size_t plane_wave = 0; plane_wave < k_plus_g_squared.size(); ++plane_wave) {
                band_kinetic_energy += mirror_factor * k_plus_g_squared[plane_wave] *
                                       std::norm(coefficients[plane_wave]);
            }
            kinetic_energy +=
                silicon.kpoint_grid[kpoint_index].weight * occupation * band_kinetic_energy;
        }
    }
    return kinetic_energy;
}

void expect_integral_is_the_kinetic_energy(int mesh) {
    const ConvergedSilicon silicon(mesh);
    const PlanewaveKohnShamSCFIterator& iterator = silicon.planewave();
    const PlanewaveKineticEnergyDensityAccumulator accumulator(iterator.planewave_basis(),
                                                               silicon.crystal_structure,
                                                               silicon.kpoint_grid,
                                                               iterator.quantum_system());
    const std::vector<std::vector<Real>> kinetic_energy_density =
        accumulator.accumulate(iterator.quantum_system().number_of_bands(), 1);

    ASSERT_EQ(kinetic_energy_density.size(), 1u);
    Real integral = 0.0;
    for (Real value : kinetic_energy_density[0]) {
        EXPECT_GE(value, 0.0);
        integral += value;
    }
    integral *= silicon.crystal_structure.cell_volume() /
                static_cast<Real>(kinetic_energy_density[0].size());

    const Real kinetic_energy = orbital_kinetic_energy_rydberg(silicon);
    EXPECT_GT(kinetic_energy, 1.0);
    // τ is in Hartree: its integral is half the Rydberg kinetic energy.
    EXPECT_NEAR(2.0 * integral, kinetic_energy, 1e-9 * kinetic_energy) << "mesh " << mesh;
}

} // namespace

/**
 * ∫ τ d³r is the kinetic energy of the occupied orbitals, exactly: on the
 * density grid |∇ψ|² is free of aliasing, so the grid sum reproduces the
 * reciprocal-space sum Σ |k+G|² |c|² to rounding. Checked with complex orbitals
 * on a k-point mesh and with the real orbitals of a Γ-only half sphere, whose
 * mirrored coefficients are a separate code path.
 */
TEST(PlanewaveKineticEnergyDensityAccumulator, IntegratesToTheOrbitalKineticEnergyOnAMesh) {
    expect_integral_is_the_kinetic_energy(2);
}

TEST(PlanewaveKineticEnergyDensityAccumulator, IntegratesToTheOrbitalKineticEnergyAtGamma) {
    expect_integral_is_the_kinetic_energy(1);
}
