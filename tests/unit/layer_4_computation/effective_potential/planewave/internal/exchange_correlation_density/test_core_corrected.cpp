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
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/von_weizsaecker.hpp"

using namespace q3;

namespace {

/// Records what a density asks of its core τ, adds 1 as the share, and hands back what it is told.
class RecordingCoreKineticEnergyDensity : public PlanewaveCoreKineticEnergyDensity {
  public:
    void add_share(int spin_index,
                   PlanewaveExchangeCorrelationDensity& seen,
                   PlanewaveExchangeCorrelationDensity& valence,
                   std::vector<Real>& kinetic_energy_density) const override {
        added_channels.push_back(spin_index);
        seen_densities.push_back(&seen.density(spin_index));
        valence_densities.push_back(&valence.density(spin_index));
        for (Real& value : kinetic_energy_density)
            value += 1.0;
    }

    [[nodiscard]] PlanewaveValenceOnlyDensityDerivative
    push_share_derivative(int spin_index,
                          PlanewaveExchangeCorrelationDensity& seen,
                          PlanewaveExchangeCorrelationDensity& valence,
                          const std::vector<Real>& derivative,
                          ExchangeCorrelationEvaluation& evaluation) const override {
        pushed_channels.push_back(spin_index);
        seen_densities.push_back(&seen.density(spin_index));
        valence_densities.push_back(&valence.density(spin_index));
        pushed_derivatives.push_back(&derivative);
        pushed_evaluations.push_back(&evaluation);
        return valence_only_to_hand_back;
    }

    /// What push_share_derivative() returns; empty unless a test sets it.
    PlanewaveValenceOnlyDensityDerivative valence_only_to_hand_back;

    mutable std::vector<int> added_channels;
    mutable std::vector<int> pushed_channels;
    mutable std::vector<const std::vector<Real>*> seen_densities;
    mutable std::vector<const std::vector<Real>*> valence_densities;
    mutable std::vector<const std::vector<Real>*> pushed_derivatives;
    mutable std::vector<const ExchangeCorrelationEvaluation*> pushed_evaluations;
};

} // namespace

/**
 * The core charge is split equally between the spin channels and added in
 * both forms; the valence density is kept beside it, unchanged.
 */
TEST(CoreCorrectedPlanewaveExchangeCorrelationDensity, AddsTheCoreChargeToEveryChannel) {
    test_support::SiliconDensityGrid silicon(2);
    silicon.add_uniform_core_charge(0.002);
    const VonWeizsaeckerPlanewaveCoreKineticEnergyDensity core_kinetic_energy_density;
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             2,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real,
                                                             core_kinetic_energy_density);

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
 * The core charge's τ is the core τ's to give: the density hands it the
 * channel, itself as the density seen and the valence density, both for the
 * share and for the derivative, and adds nothing of its own.
 */
TEST(CoreCorrectedPlanewaveExchangeCorrelationDensity,
     AsksItsCoreKineticEnergyDensityForTheShareAndTheDerivative) {
    test_support::SiliconDensityGrid silicon(2);
    silicon.add_uniform_core_charge(0.002);
    const RecordingCoreKineticEnergyDensity core_kinetic_energy_density;
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             2,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real,
                                                             core_kinetic_energy_density);

    const std::size_t points = silicon.valence_density[1].size();
    std::vector<Real> kinetic_energy_density(points, 0.07);
    density.add_kinetic_energy_density_share(1, kinetic_energy_density);
    EXPECT_EQ(core_kinetic_energy_density.added_channels, std::vector<int>{1});
    EXPECT_EQ(kinetic_energy_density, std::vector<Real>(points, 1.07));

    const ExchangeCorrelationEvaluationGrid grid({silicon.basis.fft_rho().grid_dimension_1(),
                                                  silicon.basis.fft_rho().grid_dimension_2(),
                                                  silicon.basis.fft_rho().grid_dimension_3()},
                                                 silicon.crystal);
    RecordingExchangeCorrelationEvaluation evaluation(grid, silicon.valence_density);
    const std::vector<Real> derivative(points, 1.5);
    density.push_kinetic_energy_density_share_derivative(1, derivative, evaluation);
    EXPECT_EQ(core_kinetic_energy_density.pushed_channels, std::vector<int>{1});
    ASSERT_EQ(core_kinetic_energy_density.pushed_derivatives.size(), 1U);
    EXPECT_EQ(core_kinetic_energy_density.pushed_derivatives[0], &derivative);
    EXPECT_EQ(core_kinetic_energy_density.pushed_evaluations[0], &evaluation);
    EXPECT_EQ(evaluation.number_of_gradient_derivatives, 0);

    // Handed nothing back for the valence density alone, it pushes nothing and V_xc stays whole.
    EXPECT_TRUE(std::all_of(evaluation.density_derivative_by_spin[1].begin(),
                            evaluation.density_derivative_by_spin[1].end(),
                            [](Real value) { return value == 0.0; }));
    const std::vector<Complex> exchange_correlation_potential_g(
        silicon.core_charge_density_g.size(), Complex(0.25, -0.5));
    EXPECT_EQ(density.core_charge_potential_g(exchange_correlation_potential_g),
              exchange_correlation_potential_g);

    // Both times, the density seen was this one and the valence density the one it was given.
    ASSERT_EQ(core_kinetic_energy_density.seen_densities.size(), 2U);
    for (std::size_t call = 0; call < 2; ++call) {
        EXPECT_EQ(core_kinetic_energy_density.seen_densities[call], &density.density(1));
        EXPECT_EQ(core_kinetic_energy_density.valence_densities[call], &silicon.valence_density[1]);
    }
}

/**
 * What a core τ hands back for the valence density alone is folded into the
 * potential as one density derivative, s − ∇·F, and kept: the core-charge
 * potential is V_xc less its spin average, in reciprocal space.
 */
TEST(CoreCorrectedPlanewaveExchangeCorrelationDensity,
     FoldsInTheValenceOnlyPartAndTakesItOutOfTheCoreChargePotential) {
    test_support::SiliconDensityGrid silicon(2);
    silicon.add_uniform_core_charge(0.002);
    const std::size_t points = silicon.valence_density[0].size();
    RecordingCoreKineticEnergyDensity core_kinetic_energy_density;
    PlanewaveValenceOnlyDensityDerivative& handed_back =
        core_kinetic_energy_density.valence_only_to_hand_back;
    handed_back.density_derivative.assign(points, 0.3);
    // A field with a divergence: the valence density of the other channel along x.
    handed_back.gradient_derivative.x = silicon.valence_density[1];
    handed_back.gradient_derivative.y.assign(points, 0.0);
    handed_back.gradient_derivative.z.assign(points, 0.0);
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             2,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real,
                                                             core_kinetic_energy_density);

    std::vector<Real> expected(points, 0.3);
    const PlanewaveDensityGradientOperator gradient_operator(silicon.basis, silicon.crystal);
    gradient_operator.subtract_gradient_divergence(handed_back.gradient_derivative.x,
                                                   handed_back.gradient_derivative.y,
                                                   handed_back.gradient_derivative.z,
                                                   expected);

    const ExchangeCorrelationEvaluationGrid grid({silicon.basis.fft_rho().grid_dimension_1(),
                                                  silicon.basis.fft_rho().grid_dimension_2(),
                                                  silicon.basis.fft_rho().grid_dimension_3()},
                                                 silicon.crystal);
    RecordingExchangeCorrelationEvaluation evaluation(grid, silicon.valence_density);
    density.push_kinetic_energy_density_share_derivative(
        0, std::vector<Real>(points, 1.5), evaluation);
    Real largest_divergence = 0.0;
    for (std::size_t point = 0; point < points; ++point) {
        ASSERT_NEAR(evaluation.density_derivative_by_spin[0][point], expected[point], 1e-13);
        largest_divergence = std::max(largest_divergence, std::abs(expected[point] - 0.3));
    }
    EXPECT_GT(largest_divergence, 1e-6);
    // The divergence is taken here: no gradient derivative reaches the evaluation.
    EXPECT_EQ(evaluation.number_of_gradient_derivatives, 0);

    // One of two channels pushed: the spin average holds half of it.
    std::vector<Real> spin_average(points);
    for (std::size_t point = 0; point < points; ++point) {
        spin_average[point] = 0.5 * expected[point];
    }
    std::vector<Complex> spin_average_g;
    silicon.basis.rho_r_to_g(spin_average, spin_average_g);
    const std::vector<Complex> exchange_correlation_potential_g(spin_average_g.size(),
                                                                Complex(0.25, -0.5));
    const std::vector<Complex> core_charge_potential_g =
        density.core_charge_potential_g(exchange_correlation_potential_g);
    ASSERT_EQ(core_charge_potential_g.size(), spin_average_g.size());
    for (std::size_t g_vector_index = 0; g_vector_index < spin_average_g.size(); ++g_vector_index) {
        ASSERT_NEAR(std::abs(core_charge_potential_g[g_vector_index] -
                             (Complex(0.25, -0.5) - spin_average_g[g_vector_index])),
                    0.0,
                    1e-14);
    }
}
