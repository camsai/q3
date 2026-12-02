#include <gtest/gtest.h>

#include <memory>
#include <utility>

#include "layer_4_computation/iterator/kohn_sham/planewave/internal/kinetic_energy_density_source_offer/replacing.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/refusing.hpp"

using namespace q3;

/// A source handed over replaces the one the run built.
TEST(ReplacingPlanewaveKineticEnergyDensitySourceOffer, OffersTheSourceHandedOver) {
    auto handed_over = std::make_unique<RefusingPlanewaveKineticEnergyDensitySource>(
        "the checkpoint carries no v_tau");
    const PlanewaveKineticEnergyDensitySource* handed_over_address = handed_over.get();
    ReplacingPlanewaveKineticEnergyDensitySourceOffer offer(std::move(handed_over));
    EXPECT_EQ(
        offer.offered_source(std::make_unique<NullPlanewaveKineticEnergyDensitySource>()).get(),
        handed_over_address);
}
