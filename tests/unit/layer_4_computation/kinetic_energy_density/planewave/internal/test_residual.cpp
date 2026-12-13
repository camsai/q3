#include <gtest/gtest.h>

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"

using namespace q3;

/// Two identical τ are stationary: the residual is exactly zero, whatever v_τ is.
TEST(KineticEnergyDensityResidual, IsZeroForAnUnchangedKineticEnergyDensity) {
    const std::vector<std::vector<Real>> kinetic_energy_density = {{0.2, 0.0, 0.7}};
    EXPECT_EQ(kinetic_energy_density_residual(
                  kinetic_energy_density, kinetic_energy_density, {{1.0, -3.0, 0.5}}, 2.0),
              0.0);
}

/// ½ Σ |v_τ| (Δτ)² / τ̄ times the point volume, summed over both spin channels.
TEST(KineticEnergyDensityResidual, IsTheWeightedSquaredRelativeChange) {
    const std::vector<std::vector<Real>> previous = {{1.0, 2.0}, {4.0, 0.0}};
    const std::vector<std::vector<Real>> current = {{3.0, 2.0}, {2.0, 0.0}};
    const std::vector<std::vector<Real>> kinetic_potential = {{0.5, 9.0}, {-2.0, 7.0}};
    // Channel 0: 0.5 · 2² / 2 = 1; channel 1: 2 · 2² / 3 = 8/3; the unchanged points add nothing.
    const Real expected = 0.5 * (1.0 + 8.0 / 3.0) * 0.25;
    EXPECT_DOUBLE_EQ(kinetic_energy_density_residual(previous, current, kinetic_potential, 0.25),
                     expected);
}

/// Second order in the change: a tenth of the step gives a hundredth of the residual.
TEST(KineticEnergyDensityResidual, IsSecondOrderInTheChange) {
    const std::vector<std::vector<Real>> previous = {{1.0, 2.0, 0.5}};
    const std::vector<std::vector<Real>> kinetic_potential = {{0.3, 0.4, 0.5}};
    auto residual_for = [&](Real step) {
        std::vector<std::vector<Real>> current = previous;
        for (Real& value : current[0]) {
            value *= 1.0 + step;
        }
        return kinetic_energy_density_residual(previous, current, kinetic_potential, 1.0);
    };
    EXPECT_NEAR(residual_for(1.0e-4) / residual_for(1.0e-3), 1.0e-2, 1.0e-5);
}

/// Where τ vanishes on one side the quotient stays finite: (Δτ)²/τ̄ = 2|Δτ| there.
TEST(KineticEnergyDensityResidual, StaysFiniteWhereTheKineticEnergyDensityVanishes) {
    EXPECT_DOUBLE_EQ(kinetic_energy_density_residual({{0.0}}, {{0.01}}, {{1.0}}, 1.0), 0.01);
}

/// Above every threshold a cycle can be given: an unmeasured τ never reads as converged.
TEST(KineticEnergyDensityResidual, UnmeasuredIsAboveEveryThreshold) {
    EXPECT_GT(unmeasured_kinetic_energy_density_residual, 1.0e300);
}
