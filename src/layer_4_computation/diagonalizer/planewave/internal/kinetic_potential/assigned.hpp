#pragma once

/**
 * AssignedPlanewaveKineticPotential — v_τ of one spin channel on the
 * density grid, as a functional of τ gave it, held by a solver for the solves
 * that follow.
 */

#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/kinetic_potential/init.hpp"

namespace q3 {

/// v_τ on the density grid, given to every solve's applicator.
class AssignedPlanewaveKineticPotential : public PlanewaveKineticPotential {
  public:
    /// Hold `values`, v_τ on the density grid.
    explicit AssignedPlanewaveKineticPotential(std::vector<Real> values)
        : values_(std::move(values)) {}

    /// Hand v_τ to `applicator`, which builds its kinetic-potential term from it.
    void give_to(PlanewaveHamiltonianApplicator& applicator) const override {
        applicator.set_kinetic_potential(values_);
    }

  private:
    std::vector<Real> values_;
};

} // namespace q3
