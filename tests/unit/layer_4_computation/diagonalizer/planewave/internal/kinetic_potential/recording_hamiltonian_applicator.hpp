#pragma once

/**
 * RecordingHamiltonianApplicator — an applicator that applies nothing and
 * records each v_τ it is handed, for tests of what a solver gives it.
 */

#include <stdexcept>
#include <vector>

#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/init.hpp"

namespace q3 {

/// Records set_kinetic_potential(); refuses to apply H.
class RecordingHamiltonianApplicator : public PlanewaveHamiltonianApplicator {
  public:
    void update_potential(const std::vector<Real>& /*real_space_potential*/) override {}

    void prepare_kpoint(int /*kpoint_index*/,
                        int /*number_of_plane_waves*/,
                        const std::vector<int>& /*g_vector_indices*/,
                        const std::vector<Real>& /*kinetic_energy_squared*/) override {}

    void apply_batch(const Complex* /*input_wavefunctions*/,
                     Complex* /*output_hamiltonian_wavefunctions*/,
                     int /*number_of_vectors*/) override {
        throw std::logic_error("RecordingHamiltonianApplicator does not apply H");
    }

    void set_kinetic_potential(const std::vector<Real>& kinetic_potential) override {
        kinetic_potentials.push_back(kinetic_potential);
    }

    void invalidate_smooth_potential_cache() override {}

    /// Every v_τ handed over, in order.
    std::vector<std::vector<Real>> kinetic_potentials;
};

} // namespace q3
