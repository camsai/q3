#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"

using namespace q3;

/**
 * Without a core charge the density exchange-correlation sees is the valence
 * density itself, borrowed rather than copied, and its reciprocal-space form
 * transforms back to it.
 */
TEST(ValencePlanewaveExchangeCorrelationDensity, IsTheValenceDensity) {
    test_support::SiliconDensityGrid silicon(2);
    ValencePlanewaveExchangeCorrelationDensity density(
        silicon.basis, silicon.crystal, silicon.valence_density, 2);

    EXPECT_EQ(density.number_of_spin_components(), 2);
    for (int spin = 0; spin < 2; ++spin) {
        EXPECT_EQ(&density.density(spin), &silicon.valence_density[spin]);
        EXPECT_EQ(&density.valence_density(spin), &silicon.valence_density[spin]);
        std::vector<Real> back;
        silicon.basis.rho_compact_g_to_r(density.density_g(spin), back);
        ASSERT_EQ(back.size(), silicon.valence_density[spin].size());
        for (std::size_t point = 0; point < back.size(); ++point) {
            ASSERT_NEAR(back[point], silicon.valence_density[spin][point], 1e-12)
                << "spin " << spin << ", point " << point;
        }
    }
}

/**
 * The valence density carries no τ beyond the orbitals' own: τ is left exactly
 * as it was, and a derivative with respect to τ pushes nothing.
 */
TEST(ValencePlanewaveExchangeCorrelationDensity, AddsNoShareOfTheKineticEnergyDensity) {
    test_support::SiliconDensityGrid silicon(1);
    ValencePlanewaveExchangeCorrelationDensity density(
        silicon.basis, silicon.crystal, silicon.valence_density, 1);

    const std::vector<Real> orbital_kinetic_energy_density(silicon.valence_density[0].size(), 0.07);
    std::vector<Real> kinetic_energy_density = orbital_kinetic_energy_density;
    density.add_kinetic_energy_density_share(0, kinetic_energy_density);
    EXPECT_EQ(kinetic_energy_density, orbital_kinetic_energy_density);

    const ExchangeCorrelationEvaluationGrid grid({silicon.basis.fft_rho().grid_dimension_1(),
                                                  silicon.basis.fft_rho().grid_dimension_2(),
                                                  silicon.basis.fft_rho().grid_dimension_3()},
                                                 silicon.crystal);
    RecordingExchangeCorrelationEvaluation evaluation(grid, silicon.valence_density);
    density.push_kinetic_energy_density_share_derivative(
        0, std::vector<Real>(kinetic_energy_density.size(), 1.5), evaluation);
    EXPECT_EQ(evaluation.number_of_gradient_derivatives, 0);
    for (Real value : evaluation.density_derivative_by_spin[0]) {
        ASSERT_EQ(value, 0.0);
    }

    // With no share of τ, any added charge feels V_xc itself.
    const std::vector<Complex> exchange_correlation_potential_g = {Complex(-0.6, 0.0),
                                                                   Complex(0.01, -0.02)};
    EXPECT_EQ(density.core_charge_potential_g(exchange_correlation_potential_g),
              exchange_correlation_potential_g);
}
