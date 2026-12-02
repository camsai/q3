#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/core_corrected.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"

using namespace q3;

namespace {

/// |∇ρ|² at one point.
Real gradient_squared(const ExchangeCorrelationEvaluationVectorField& gradient, std::size_t point) {
    return gradient.x[point] * gradient.x[point] + gradient.y[point] * gradient.y[point] +
           gradient.z[point] * gradient.z[point];
}

} // namespace

/**
 * The core charge is split equally between the spin channels and added in
 * both forms; the valence density is kept beside it, unchanged.
 */
TEST(CoreCorrectedPlanewaveExchangeCorrelationDensity, AddsTheCoreChargeToEveryChannel) {
    test_support::SiliconDensityGrid silicon(2);
    silicon.add_uniform_core_charge(0.002);
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             2,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real);

    for (int spin = 0; spin < 2; ++spin) {
        EXPECT_EQ(&density.valence_density(spin), &silicon.valence_density[spin]);
        std::vector<Real> back;
        silicon.basis.rho_compact_g_to_r(density.density_g(spin), back);
        for (std::size_t point = 0; point < back.size(); ++point) {
            ASSERT_NEAR(
                density.density(spin)[point], silicon.valence_density[spin][point] + 0.002, 1e-15);
            ASSERT_NEAR(back[point], density.density(spin)[point], 1e-12)
                << "spin " << spin << ", point " << point;
        }
    }
}

/**
 * The core charge's τ is the least a density can have: the von Weizsäcker
 * W = |∇ρ|²/(8ρ) of the density seen minus that of the valence density. A
 * derivative d with respect to τ pushes d times W's derivatives, the same
 * difference: one density derivative and one gradient derivative.
 */
TEST(CoreCorrectedPlanewaveExchangeCorrelationDensity, GivesTheCoreItsVonWeizsaeckerShareOfTau) {
    test_support::SiliconDensityGrid silicon(1);
    silicon.add_uniform_core_charge(0.002);
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             1,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real);
    ValencePlanewaveExchangeCorrelationDensity valence(
        silicon.basis, silicon.crystal, silicon.valence_density, 1);

    const std::size_t points = silicon.valence_density[0].size();
    std::vector<Real> kinetic_energy_density(points, 0.07);
    density.add_kinetic_energy_density_share(0, kinetic_energy_density);
    const ExchangeCorrelationEvaluationVectorField& seen_gradient = density.density_gradient(0);
    const ExchangeCorrelationEvaluationVectorField& valence_gradient = valence.density_gradient(0);
    Real largest_share = 0.0;
    for (std::size_t point = 0; point < points; ++point) {
        const Real seen = density.density(0)[point];
        const Real valence_value = silicon.valence_density[0][point];
        const Real share = gradient_squared(seen_gradient, point) / (8.0 * seen) -
                           gradient_squared(valence_gradient, point) / (8.0 * valence_value);
        ASSERT_NEAR(kinetic_energy_density[point], 0.07 + share, 1e-14) << "point " << point;
        largest_share = std::max(largest_share, std::abs(share));
    }
    EXPECT_GT(largest_share, 1e-6);

    const ExchangeCorrelationEvaluationGrid grid({silicon.basis.fft_rho().grid_dimension_1(),
                                                  silicon.basis.fft_rho().grid_dimension_2(),
                                                  silicon.basis.fft_rho().grid_dimension_3()},
                                                 silicon.crystal);
    RecordingExchangeCorrelationEvaluation evaluation(grid, silicon.valence_density);
    const Real derivative = 1.5;
    density.push_kinetic_energy_density_share_derivative(
        0, std::vector<Real>(points, derivative), evaluation);
    EXPECT_EQ(evaluation.number_of_gradient_derivatives, 1);
    for (std::size_t point = 0; point < points; ++point) {
        const Real seen = density.density(0)[point];
        const Real valence_value = silicon.valence_density[0][point];
        const Real expected =
            derivative *
            (-gradient_squared(seen_gradient, point) / (8.0 * seen * seen) +
             gradient_squared(valence_gradient, point) / (8.0 * valence_value * valence_value));
        ASSERT_NEAR(evaluation.density_derivative_by_spin[0][point], expected, 1e-12)
            << "point " << point;
    }
}
