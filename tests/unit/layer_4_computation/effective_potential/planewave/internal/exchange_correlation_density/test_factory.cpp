#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/factory.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/von_weizsaecker.hpp"

using namespace q3;

/**
 * No core charge: the density seen is the valence density itself, with no τ
 * share. A core charge: the density seen is the valence density plus it, and
 * the core is given its share of τ.
 */
TEST(CreatePlanewaveExchangeCorrelationDensity, AddsACoreChargeOnlyWhenThereIsOne) {
    test_support::SiliconDensityGrid silicon(1);
    const VonWeizsaeckerPlanewaveCoreKineticEnergyDensity core_kinetic_energy_density;
    const std::unique_ptr<PlanewaveExchangeCorrelationDensity> without_core =
        create_planewave_exchange_correlation_density(silicon.basis,
                                                      silicon.crystal,
                                                      silicon.valence_density,
                                                      1,
                                                      silicon.core_charge_density_g,
                                                      silicon.core_charge_density_real,
                                                      core_kinetic_energy_density);
    EXPECT_EQ(&without_core->density(0), &silicon.valence_density[0]);
    std::vector<Real> kinetic_energy_density(silicon.valence_density[0].size(), 0.07);
    without_core->add_kinetic_energy_density_share(0, kinetic_energy_density);
    EXPECT_EQ(kinetic_energy_density, std::vector<Real>(silicon.valence_density[0].size(), 0.07));

    silicon.add_uniform_core_charge(0.002);
    const std::unique_ptr<PlanewaveExchangeCorrelationDensity> with_core =
        create_planewave_exchange_correlation_density(silicon.basis,
                                                      silicon.crystal,
                                                      silicon.valence_density,
                                                      1,
                                                      silicon.core_charge_density_g,
                                                      silicon.core_charge_density_real,
                                                      core_kinetic_energy_density);
    EXPECT_NE(&with_core->density(0), &silicon.valence_density[0]);
    EXPECT_EQ(&with_core->valence_density(0), &silicon.valence_density[0]);
    EXPECT_NEAR(with_core->density(0)[0], silicon.valence_density[0][0] + 0.002, 1e-15);
    with_core->add_kinetic_energy_density_share(0, kinetic_energy_density);
    EXPECT_NE(kinetic_energy_density, std::vector<Real>(silicon.valence_density[0].size(), 0.07));
}
