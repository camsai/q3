#pragma once

/**
 * NullPlanewaveKineticPotential — no v_τ: what a solver holds until it is
 * handed one, and for the whole run of a functional that does not read τ.
 * The applicator keeps the null term it was built with.
 */

#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/kinetic_potential/init.hpp"

namespace q3 {

/// No kinetic potential to give.
class NullPlanewaveKineticPotential : public PlanewaveKineticPotential {
  public:
    /// Nothing to give.
    void give_to(PlanewaveHamiltonianApplicator& /*applicator*/) const override {}
};

} // namespace q3
