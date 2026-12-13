/**
 * The τ of a core charge that comes with none, read through the core-corrected
 * density it is given to, on silicon's density grid with a uniform core charge.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include "layer_3_representation/basis/planewave/density_gradient_operator.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/core_corrected.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/von_weizsaecker.hpp"

using namespace q3;

namespace {

/// |∇ρ|² at one point.
Real gradient_squared(const ExchangeCorrelationEvaluationVectorField& gradient, std::size_t point) {
    return gradient.x[point] * gradient.x[point] + gradient.y[point] * gradient.y[point] +
           gradient.z[point] * gradient.z[point];
}

} // namespace

/**
 * The core charge's τ is the least a density can have: the von Weizsäcker
 * W = |∇ρ|²/(8ρ) of the density seen minus that of the valence density. A
 * derivative d with respect to τ pushes d times W's derivatives in two parts:
 * at the density seen, a density derivative and a gradient derivative; and
 * minus the same at the valence density, handed back and pushed by the density
 * as one density derivative with the divergence already taken. That second
 * part is what the valence density feels and a core charge does not, and the
 * core-charge potential is V_xc with exactly it removed.
 */
TEST(VonWeizsaeckerPlanewaveCoreKineticEnergyDensity, GivesTheCoreItsVonWeizsaeckerShareOfTau) {
    test_support::SiliconDensityGrid silicon(1);
    silicon.add_uniform_core_charge(0.002);
    const VonWeizsaeckerPlanewaveCoreKineticEnergyDensity core_kinetic_energy_density;
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             1,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real,
                                                             core_kinetic_energy_density);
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

    // The part only the valence density feels: −d ∂W/∂ρ + ∇·(d ∂W/∂∇ρ) at the valence density.
    std::vector<Real> valence_only_potential(points);
    ExchangeCorrelationEvaluationVectorField valence_field{
        std::vector<Real>(points), std::vector<Real>(points), std::vector<Real>(points)};
    for (std::size_t point = 0; point < points; ++point) {
        const Real valence_value = silicon.valence_density[0][point];
        valence_only_potential[point] = derivative * gradient_squared(valence_gradient, point) /
                                        (8.0 * valence_value * valence_value);
        const Real factor = -derivative / (4.0 * valence_value);
        valence_field.x[point] = factor * valence_gradient.x[point];
        valence_field.y[point] = factor * valence_gradient.y[point];
        valence_field.z[point] = factor * valence_gradient.z[point];
    }
    const PlanewaveDensityGradientOperator gradient_operator(silicon.basis, silicon.crystal);
    gradient_operator.subtract_gradient_divergence(
        valence_field.x, valence_field.y, valence_field.z, valence_only_potential);

    Real largest_valence_only = 0.0;
    for (std::size_t point = 0; point < points; ++point) {
        const Real seen = density.density(0)[point];
        const Real expected =
            -derivative * gradient_squared(seen_gradient, point) / (8.0 * seen * seen) +
            valence_only_potential[point];
        ASSERT_NEAR(evaluation.density_derivative_by_spin[0][point], expected, 1e-12)
            << "point " << point;
        largest_valence_only =
            std::max(largest_valence_only, std::abs(valence_only_potential[point]));
    }
    EXPECT_GT(largest_valence_only, 1e-4);

    // The core-charge potential is V_xc less that part, in reciprocal space.
    std::vector<Complex> valence_only_potential_g;
    silicon.basis.rho_r_to_g(valence_only_potential, valence_only_potential_g);
    std::vector<Complex> exchange_correlation_potential_g(valence_only_potential_g.size());
    for (std::size_t g_vector_index = 0; g_vector_index < exchange_correlation_potential_g.size();
         ++g_vector_index) {
        exchange_correlation_potential_g[g_vector_index] =
            Complex(0.01 * static_cast<Real>(g_vector_index % 7), -0.02);
    }
    const std::vector<Complex> core_charge_potential_g =
        density.core_charge_potential_g(exchange_correlation_potential_g);
    ASSERT_EQ(core_charge_potential_g.size(), exchange_correlation_potential_g.size());
    for (std::size_t g_vector_index = 0; g_vector_index < core_charge_potential_g.size();
         ++g_vector_index) {
        ASSERT_NEAR(std::abs(core_charge_potential_g[g_vector_index] -
                             (exchange_correlation_potential_g[g_vector_index] -
                              valence_only_potential_g[g_vector_index])),
                    0.0,
                    1e-14)
            << "G-vector " << g_vector_index;
    }
}

/**
 * What the variant itself hands back: the valence-only half, unreduced, and
 * nothing of it pushed. The seen half alone reaches the evaluation.
 */
TEST(VonWeizsaeckerPlanewaveCoreKineticEnergyDensity, HandsBackTheHalfOnlyTheValenceDensityFeels) {
    test_support::SiliconDensityGrid silicon(1);
    silicon.add_uniform_core_charge(0.002);
    const VonWeizsaeckerPlanewaveCoreKineticEnergyDensity core_kinetic_energy_density;
    CoreCorrectedPlanewaveExchangeCorrelationDensity seen(silicon.basis,
                                                          silicon.crystal,
                                                          silicon.valence_density,
                                                          1,
                                                          silicon.core_charge_density_g,
                                                          silicon.core_charge_density_real,
                                                          core_kinetic_energy_density);
    ValencePlanewaveExchangeCorrelationDensity valence(
        silicon.basis, silicon.crystal, silicon.valence_density, 1);
    const std::size_t points = silicon.valence_density[0].size();
    const ExchangeCorrelationEvaluationGrid grid({silicon.basis.fft_rho().grid_dimension_1(),
                                                  silicon.basis.fft_rho().grid_dimension_2(),
                                                  silicon.basis.fft_rho().grid_dimension_3()},
                                                 silicon.crystal);
    RecordingExchangeCorrelationEvaluation evaluation(grid, silicon.valence_density);
    const Real derivative = 1.5;
    const PlanewaveValenceOnlyDensityDerivative valence_only =
        core_kinetic_energy_density.push_share_derivative(
            0, seen, valence, std::vector<Real>(points, derivative), evaluation);

    ASSERT_FALSE(valence_only.empty());
    ASSERT_EQ(valence_only.density_derivative.size(), points);
    const ExchangeCorrelationEvaluationVectorField& seen_gradient = seen.density_gradient(0);
    const ExchangeCorrelationEvaluationVectorField& valence_gradient = valence.density_gradient(0);
    for (std::size_t point = 0; point < points; ++point) {
        const Real seen_value = seen.density(0)[point];
        const Real valence_value = silicon.valence_density[0][point];
        // −d ∂W/∂ρ and −d ∂W/∂∇ρ at the valence density.
        ASSERT_NEAR(valence_only.density_derivative[point],
                    derivative * gradient_squared(valence_gradient, point) /
                        (8.0 * valence_value * valence_value),
                    1e-12);
        ASSERT_NEAR(valence_only.gradient_derivative.x[point],
                    -derivative * valence_gradient.x[point] / (4.0 * valence_value),
                    1e-12);
        // Pushed: d ∂W/∂ρ at the density seen, and nothing of the valence half.
        ASSERT_NEAR(evaluation.density_derivative_by_spin[0][point],
                    -derivative * gradient_squared(seen_gradient, point) /
                        (8.0 * seen_value * seen_value),
                    1e-12);
    }
    EXPECT_EQ(evaluation.number_of_gradient_derivatives, 1);
}
