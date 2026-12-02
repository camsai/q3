#pragma once

/**
 * OwnPlanewaveKineticEnergyDensitySourceOffer — nothing was handed over: a run
 * offers the τ source it builds itself.
 */

#include <memory>

#include "layer_4_computation/iterator/kohn_sham/planewave/internal/kinetic_energy_density_source_offer/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// Keeps the run's own τ source.
class OwnPlanewaveKineticEnergyDensitySourceOffer
    : public PlanewaveKineticEnergyDensitySourceOffer {
  public:
    /// `own_source`, unchanged.
    [[nodiscard]] std::unique_ptr<PlanewaveKineticEnergyDensitySource>
    offered_source(std::unique_ptr<PlanewaveKineticEnergyDensitySource> own_source) override {
        return own_source;
    }
};

} // namespace q3
