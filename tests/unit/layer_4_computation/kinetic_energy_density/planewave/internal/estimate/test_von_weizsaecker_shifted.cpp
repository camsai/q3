#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/von_weizsaecker_shifted.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/// A positive field on the density grid of `basis`, standing in for the orbitals' τ.
std::vector<std::vector<Real>> some_orbital_tau(const PlanewaveBasis& basis) {
    std::vector<Real> values(static_cast<std::size_t>(basis.fft_rho().total_grid_points()));
    for (std::size_t point = 0; point < values.size(); ++point) {
        values[point] = 0.1 + 0.001 * static_cast<Real>(point % 13);
    }
    return {values};
}

} // namespace

/// For the orbitals' own density the von Weizsäcker shift cancels: τ is the orbitals', exactly.
TEST(VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate,
     IsTheOrbitalsTauForTheirOwnDensity) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const std::vector<std::vector<Real>> density{silicon.scf_iterator->charge_density_real()};
    const VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate estimate(
        some_orbital_tau(basis), density, basis, silicon.crystal_structure);
    EXPECT_EQ(estimate.values_for(density), some_orbital_tau(basis));
    EXPECT_EQ(estimate.orbital_values(), some_orbital_tau(basis));
}

/**
 * For another density -- the mixed one -- the von Weizsäcker part moves:
 * τ = τ_orbitals − τ_W[ρ_orbitals] + τ_W[ρ], while the orbitals' own τ stays.
 */
TEST(VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate,
     MovesTheVonWeizsaeckerPartToTheDensity) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const PlanewaveVonWeizsaeckerKineticEnergyDensity von_weizsaecker(basis,
                                                                      silicon.crystal_structure);
    const std::vector<std::vector<Real>> orbital_density{
        silicon.scf_iterator->charge_density_real()};
    std::vector<std::vector<Real>> mixed_density = orbital_density;
    for (std::size_t point = 0; point < mixed_density[0].size(); ++point) {
        mixed_density[0][point] *= 1.0 + 0.2 * static_cast<Real>(point % 5) / 5.0;
    }
    const VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate estimate(
        some_orbital_tau(basis), orbital_density, basis, silicon.crystal_structure);

    const std::vector<Real> of_orbital_density = von_weizsaecker.values(orbital_density)[0];
    const std::vector<Real> of_mixed_density = von_weizsaecker.values(mixed_density)[0];
    const std::vector<Real> values = estimate.values_for(mixed_density)[0];
    const std::vector<Real> orbital_tau = some_orbital_tau(basis)[0];
    for (std::size_t point = 0; point < values.size(); ++point) {
        ASSERT_EQ(values[point],
                  orbital_tau[point] + (of_mixed_density[point] - of_orbital_density[point]))
            << "grid point " << point;
    }
    EXPECT_EQ(estimate.orbital_values(), some_orbital_tau(basis));
}

/**
 * The residual of a later set of orbitals is kinetic_energy_density_residual()
 * of their τ against this estimate's: zero for the same τ, and positive, by
 * that function's value, once τ has moved.
 */
TEST(VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate,
     MeasuresTheChangeToTheNextOrbitalsTau) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const std::vector<std::vector<Real>> density{silicon.scf_iterator->charge_density_real()};
    const std::vector<std::vector<Real>> orbital_tau = some_orbital_tau(basis);
    const VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate estimate(
        orbital_tau, density, basis, silicon.crystal_structure);
    const std::vector<std::vector<Real>> kinetic_potential{
        std::vector<Real>(orbital_tau[0].size(), 0.4)};

    EXPECT_EQ(estimate.residual_of(orbital_tau, kinetic_potential), 0.0);

    std::vector<std::vector<Real>> later_tau = orbital_tau;
    for (Real& value : later_tau[0]) {
        value *= 1.01;
    }
    const Real point_volume = silicon.crystal_structure.cell_volume() /
                              static_cast<Real>(basis.fft_rho().total_grid_points());
    const Real residual = estimate.residual_of(later_tau, kinetic_potential);
    EXPECT_GT(residual, 0.0);
    EXPECT_DOUBLE_EQ(
        residual,
        kinetic_energy_density_residual(orbital_tau, later_tau, kinetic_potential, point_volume));
}
