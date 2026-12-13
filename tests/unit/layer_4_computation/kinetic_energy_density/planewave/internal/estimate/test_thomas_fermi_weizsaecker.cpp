#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/thomas_fermi_weizsaecker.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

/**
 * A uniform gas has no gradient, so its estimate is the Thomas-Fermi value
 * alone: 2 · c (ρ/2)^(5/3) for an unpolarized field, the two channels' sum.
 */
TEST(ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate, AUniformDensityGivesThomasFermi) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate estimate(
        basis, silicon.crystal_structure);
    const Real density = 0.03;
    const std::vector<std::vector<Real>> uniform{
        std::vector<Real>(static_cast<std::size_t>(basis.fft_rho().total_grid_points()), density)};
    const Real expected = 2.0 * constants::thomas_fermi_kinetic_energy_density_coefficient *
                          std::pow(0.5 * density, 5.0 / 3.0);
    const std::vector<std::vector<Real>> values = estimate.values_for(uniform);
    for (Real value : values[0]) {
        ASSERT_NEAR(value, expected, 1e-12 * expected);
    }
}

/**
 * The estimate keeps the bound every orbital τ satisfies, τ ≥ |∇ρ|²/(8ρ), on a
 * density that varies as a crystal's does; and an unpolarized field gives the
 * sum of its two half channels, von Weizsäcker term included.
 */
TEST(ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate,
     KeepsTheVonWeizsaeckerBoundAndAddsUpOverSpin) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate estimate(
        basis, silicon.crystal_structure);
    const PlanewaveVonWeizsaeckerKineticEnergyDensity von_weizsaecker(basis,
                                                                      silicon.crystal_structure);
    const std::vector<std::vector<Real>> unpolarized{silicon.scf_iterator->charge_density_real()};
    std::vector<Real> half = unpolarized[0];
    for (Real& value : half) {
        value *= 0.5;
    }
    const std::vector<std::vector<Real>> polarized{half, half};

    const std::vector<Real> total = estimate.values_for(unpolarized)[0];
    const std::vector<Real> bound = von_weizsaecker.values(unpolarized)[0];
    const std::vector<std::vector<Real>> channels = estimate.values_for(polarized);
    ASSERT_EQ(channels.size(), 2u);
    for (std::size_t point = 0; point < total.size(); ++point) {
        ASSERT_GE(total[point], bound[point]) << "grid point " << point;
        ASSERT_NEAR(channels[0][point] + channels[1][point], total[point], 1e-12 * total[point])
            << "grid point " << point;
    }
}

/// No orbitals exist before the first diagonalization: their τ is refused.
TEST(ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate, HasNoOrbitalValues) {
    const ConvergedSilicon silicon(1);
    const ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate estimate(
        silicon.planewave().planewave_basis(), silicon.crystal_structure);
    EXPECT_THROW((void)estimate.orbital_values(), std::logic_error);
}

/// With no orbitals of its own, the estimate cannot call a first set of orbitals stationary.
TEST(ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate,
     ReportsTheFirstOrbitalsAsUnconverged) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate estimate(
        basis, silicon.crystal_structure);
    const std::vector<std::vector<Real>> field{
        std::vector<Real>(static_cast<std::size_t>(basis.fft_rho().total_grid_points()), 0.1)};
    EXPECT_EQ(estimate.residual_of(field, field), unmeasured_kinetic_energy_density_residual);
}
