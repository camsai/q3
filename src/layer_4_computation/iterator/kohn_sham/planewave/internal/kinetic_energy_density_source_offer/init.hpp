#pragma once

/**
 * PlanewaveKineticEnergyDensitySourceOffer — what a run was handed, before it
 * started, to use as the τ source of a functional that reads τ.
 *
 * A run builds that source itself, from its own orbitals. A run that must not
 * -- a non-self-consistent pass, which diagonalizes once in the potential an
 * SCF converged to, v_τ included -- is handed the SCF's saved τ and v_τ
 * instead. Which of the two a run holds decides which source it offers:
 *
 *   OwnPlanewaveKineticEnergyDensitySourceOffer        nothing handed over: the run's own
 *   ReplacingPlanewaveKineticEnergyDensitySourceOffer   the source handed over, in its place
 *
 * create_planewave_kinetic_energy_density_source() then gives that
 * source to a functional that reads τ, and the null source to any other.
 */

#include <memory>

#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// Decides between a run's own τ source and one it was handed.
class PlanewaveKineticEnergyDensitySourceOffer {
  public:
    virtual ~PlanewaveKineticEnergyDensitySourceOffer() = default;

    /// The source a functional that reads τ is offered, given the run's `own_source`.
    [[nodiscard]] virtual std::unique_ptr<PlanewaveKineticEnergyDensitySource>
    offered_source(std::unique_ptr<PlanewaveKineticEnergyDensitySource> own_source) = 0;
};

} // namespace q3
