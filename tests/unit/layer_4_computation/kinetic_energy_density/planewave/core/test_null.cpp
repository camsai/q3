/**
 * The core τ of a run whose functional does not read τ: never asked, and
 * refusing if it is, as a misdeclared functional would make it.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/core_corrected.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/null.hpp"

using namespace q3;

TEST(NullPlanewaveCoreKineticEnergyDensity, RefusesTheShareAndTheDerivative) {
    test_support::SiliconDensityGrid silicon(1);
    silicon.add_uniform_core_charge(0.002);
    const NullPlanewaveCoreKineticEnergyDensity core_kinetic_energy_density;
    CoreCorrectedPlanewaveExchangeCorrelationDensity density(silicon.basis,
                                                             silicon.crystal,
                                                             silicon.valence_density,
                                                             1,
                                                             silicon.core_charge_density_g,
                                                             silicon.core_charge_density_real,
                                                             core_kinetic_energy_density);
    const std::size_t points = silicon.valence_density[0].size();

    // The density itself is the core-corrected one: only the core's τ is missing.
    EXPECT_EQ(density.density(0).size(), points);
    std::vector<Real> kinetic_energy_density(points, 0.07);
    EXPECT_THROW(density.add_kinetic_energy_density_share(0, kinetic_energy_density),
                 std::logic_error);

    const ExchangeCorrelationEvaluationGrid grid({silicon.basis.fft_rho().grid_dimension_1(),
                                                  silicon.basis.fft_rho().grid_dimension_2(),
                                                  silicon.basis.fft_rho().grid_dimension_3()},
                                                 silicon.crystal);
    RecordingExchangeCorrelationEvaluation evaluation(grid, silicon.valence_density);
    EXPECT_THROW(density.push_kinetic_energy_density_share_derivative(
                     0, std::vector<Real>(points, 1.5), evaluation),
                 std::logic_error);
}
