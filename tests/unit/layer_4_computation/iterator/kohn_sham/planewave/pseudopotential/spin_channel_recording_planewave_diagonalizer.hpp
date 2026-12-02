#pragma once

/**
 * SpinChannelRecordingPlanewaveDiagonalizer — a solver that solves nothing and
 * records, for each solve() it is asked for, what it had last been assigned:
 * the Hubbard D matrix, and how often its local-potential cache had been
 * invalidated. For tests of what an iterator gives its solver before the
 * k-points of one spin channel.
 *
 * It observes the D matrix and the cache invalidation only. The iterator's
 * prepare_diagonalizer_for_spin_channel() assigns both in the same call as
 * v_τ, so a solve seen with its own channel's D matrix and a fresh cache was
 * prepared by that call; v_τ itself is not recorded.
 */

#include <string>
#include <vector>

#include "layer_4_computation/diagonalizer/planewave/init.hpp"

namespace q3::test_support {

/// Leaves the starting wavefunctions as they are; keeps one record per solve().
class SpinChannelRecordingPlanewaveDiagonalizer : public PlanewaveDiagonalizer {
  public:
    /// What the solver held when one k-point state was solved.
    struct Solve {
        int kpoint_index_state;
        int spin_index;
        /// The matrix of the last set_hubbard_d_matrix(); null if there was none.
        const std::vector<Complex>* hubbard_d_matrix;
        /// How many times invalidate_smooth_potential_cache() had been called.
        int number_of_cache_invalidations;
    };

    void
    solve(int kpoint_index_state,
          int /*kpoint_index*/,
          int /*number_of_plane_waves*/,
          int /*number_of_bands*/,
          const std::vector<int>& /*g_vector_indices*/,
          const std::vector<Real>& /*kinetic_energy_squared*/,
          const std::vector<Real>& /*real_space_potential*/,
          const Crystal& /*crystal_structure*/,
          const KPointsGrid& kpoint_grid,
          const PlanewaveBasis& /*planewave_basis*/,
          const NormConservingPlanewaveKohnShamQuantumSystem& /*pseudopotential_quantum_system*/,
          PlanewaveKohnShamQuantumSystem& /*quantum_system*/) override {
        solves_.push_back(Solve{kpoint_index_state,
                                kpoint_index_state / kpoint_grid.number_of_kpoints(),
                                hubbard_d_matrix_,
                                number_of_cache_invalidations_});
    }

    [[nodiscard]] std::string name() const override {
        return "spin-channel-recording";
    }

    void set_hubbard_d_matrix(const std::vector<Complex>* dense_d_matrix_column_major) override {
        hubbard_d_matrix_ = dense_d_matrix_column_major;
    }

    void invalidate_smooth_potential_cache() override {
        ++number_of_cache_invalidations_;
    }

    /// Every solve() so far, in order.
    [[nodiscard]] const std::vector<Solve>& solves() const {
        return solves_;
    }

  private:
    const std::vector<Complex>* hubbard_d_matrix_ = nullptr;
    int number_of_cache_invalidations_ = 0;
    std::vector<Solve> solves_;
};

} // namespace q3::test_support
