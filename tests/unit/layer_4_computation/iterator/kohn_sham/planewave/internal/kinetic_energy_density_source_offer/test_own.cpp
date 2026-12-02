#include <gtest/gtest.h>

#include <memory>
#include <utility>

#include "layer_4_computation/iterator/kohn_sham/planewave/internal/kinetic_energy_density_source_offer/own.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"

using namespace q3;

/// With nothing handed over, a run offers its own source.
TEST(OwnPlanewaveKineticEnergyDensitySourceOffer, KeepsTheRunsOwnSource) {
    OwnPlanewaveKineticEnergyDensitySourceOffer offer;
    auto own_source = std::make_unique<NullPlanewaveKineticEnergyDensitySource>();
    const PlanewaveKineticEnergyDensitySource* own_address = own_source.get();
    EXPECT_EQ(offer.offered_source(std::move(own_source)).get(), own_address);
}
