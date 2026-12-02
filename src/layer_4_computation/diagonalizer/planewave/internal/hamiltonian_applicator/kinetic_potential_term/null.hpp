#pragma once

/**
 * NullPlanewaveKineticPotentialTerm — no dependence on τ, nothing to add.
 *
 * What an applicator holds for an LDA or a GGA, and until it is handed a
 * kinetic potential. Both methods do nothing, so a functional without the
 * dependence pays for one virtual call per batch and no arithmetic.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/init.hpp"

namespace q3 {

/// The kinetic-potential term of a functional that does not depend on τ.
class NullPlanewaveKineticPotentialTerm : public PlanewaveKineticPotentialTerm {
  public:
    /// Nothing to set up.
    void prepare_kpoint(int /*kpoint_index*/,
                        int /*number_of_plane_waves*/,
                        const std::vector<int>& /*g_vector_indices*/) override {}

    /// Adds nothing.
    void add_to(const Complex* /*input_wavefunctions*/,
                Complex* /*output_hamiltonian_wavefunctions*/,
                int /*number_of_vectors*/) const override {}
};

} // namespace q3
