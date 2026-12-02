#pragma once

/**
 * PlanewaveKineticPotentialTerm — the part of H|ψ⟩ a functional's dependence on
 * the kinetic energy density adds.
 *
 * A functional of τ = ½ Σ f |∇ψ|² contributes to the Hamiltonian, through
 * δE/δψ*, the operator
 *
 *     H_τ ψ = −½ ∇·( v_τ ∇ψ ),        v_τ(r) = ∂e/∂τ,
 *
 * which is a kinetic operator with a position-dependent inverse mass rather
 * than a local potential, so it cannot be folded into V_eff: it has to be
 * applied to every orbital beside the local potential. This is that term, as
 * its own object so that the applicator holds one whether or not the functional
 * has such a dependence:
 *
 *   NullPlanewaveKineticPotentialTerm             adds nothing; what an applicator holds until it
 *                                                 is handed a kinetic potential
 *   SerialAssignedPlanewaveKineticPotentialTerm   applies it through the density grid
 *   GPUAssignedPlanewaveKineticPotentialTerm      waits for the device, then applies the serial
 *                                                 term to the device run's vectors
 *
 * The factory (factory.hpp) builds the variant an applicator asks for when it
 * is assigned a kinetic potential, and an applicator is assigned one only by a
 * run whose functional reads τ (see PlanewaveKineticEnergyDensitySource), so
 * applying H never asks which kind of functional is running.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// Adds −½∇·(v_τ∇ψ) to H|ψ⟩ for the vectors of one k-point.
class PlanewaveKineticPotentialTerm {
  public:
    virtual ~PlanewaveKineticPotentialTerm() = default;

    /// Set up for the plane waves of one k-point, as the applicator's prepare_kpoint() does.
    virtual void prepare_kpoint(int kpoint_index,
                                int number_of_plane_waves,
                                const std::vector<int>& g_vector_indices) = 0;

    /**
     * Add the term for `number_of_vectors` coefficient vectors, each of the
     * prepared k-point's plane waves, stored one after another.
     */
    virtual void add_to(const Complex* input_wavefunctions,
                        Complex* output_hamiltonian_wavefunctions,
                        int number_of_vectors) const = 0;
};

} // namespace q3
