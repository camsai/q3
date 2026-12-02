#pragma once

/**
 * PlanewaveKineticPotential — the v_τ a solver keeps between its solves.
 *
 * A run whose functional reads the kinetic energy density hands its solver v_τ
 * of a spin channel before the channel's first k-point (see
 * PlanewaveKineticEnergyDensitySource::hand_kinetic_potential_to()),
 * and the solver gives it to the Hamiltonian applicator of every solve that
 * follows, before the k-point is prepared: the applicator may not exist yet
 * when v_τ arrives. Which of the two a solver holds says whether there is
 * anything to give:
 *
 *   NullPlanewaveKineticPotential       nothing was handed over; the applicator keeps its null term
 *   AssignedPlanewaveKineticPotential   v_τ on the density grid, given to every solve
 */

#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/init.hpp"

namespace q3 {

/// What a solver gives each solve's applicator for the term −½∇·(v_τ∇ψ).
class PlanewaveKineticPotential {
  public:
    virtual ~PlanewaveKineticPotential() = default;

    /// Give `applicator` the kinetic potential, before it prepares a k-point.
    virtual void give_to(PlanewaveHamiltonianApplicator& applicator) const = 0;
};

} // namespace q3
