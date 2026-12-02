#pragma once

/**
 * ReplacingPlanewaveKineticEnergyDensitySourceOffer — a τ source handed to a run
 * before it started, offered in place of the run's own.
 *
 * A non-self-consistent pass is handed the source of the SCF's checkpoint
 * (create_checkpoint_planewave_kinetic_energy_density_source()). The
 * source is given up to the run that starts next; the run then holds the null
 * offer again.
 */

#include <memory>
#include <utility>

#include "layer_4_computation/iterator/kohn_sham/planewave/internal/kinetic_energy_density_source_offer/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// Offers the source it was handed instead of the run's own.
class ReplacingPlanewaveKineticEnergyDensitySourceOffer
    : public PlanewaveKineticEnergyDensitySourceOffer {
  public:
    /// Hand over `source`.
    explicit ReplacingPlanewaveKineticEnergyDensitySourceOffer(
        std::unique_ptr<PlanewaveKineticEnergyDensitySource> source)
        : source_(std::move(source)) {}

    /// The source handed over; `own_source` is dropped.
    [[nodiscard]] std::unique_ptr<PlanewaveKineticEnergyDensitySource>
    offered_source(std::unique_ptr<PlanewaveKineticEnergyDensitySource> /*own_source*/) override {
        return std::move(source_);
    }

  private:
    std::unique_ptr<PlanewaveKineticEnergyDensitySource> source_;
};

} // namespace q3
