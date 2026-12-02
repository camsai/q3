#pragma once

/**
 * RecordingPlanewaveDiagonalizer — a solver that solves nothing and records each
 * v_τ it is handed, for tests of what a τ source gives a solver.
 */

#include <stdexcept>
#include <string>
#include <vector>

#include "layer_4_computation/diagonalizer/planewave/init.hpp"

namespace q3 {

/// Records set_kinetic_potential(); refuses to solve.
class RecordingPlanewaveDiagonalizer : public PlanewaveDiagonalizer {
  public:
    void
    solve(int /*kpoint_index_state*/,
          int /*kpoint_index*/,
          int /*number_of_plane_waves*/,
          int /*number_of_bands*/,
          const std::vector<int>& /*g_vector_indices*/,
          const std::vector<Real>& /*kinetic_energy_squared*/,
          const std::vector<Real>& /*real_space_potential*/,
          const Crystal& /*crystal_structure*/,
          const KPointsGrid& /*kpoint_grid*/,
          const PlanewaveBasis& /*planewave_basis*/,
          const NormConservingPlanewaveKohnShamQuantumSystem& /*pseudopotential_quantum_system*/,
          PlanewaveKohnShamQuantumSystem& /*quantum_system*/) override {
        throw std::logic_error("RecordingPlanewaveDiagonalizer does not solve");
    }

    [[nodiscard]] std::string name() const override {
        return "recording";
    }

    void set_kinetic_potential(const std::vector<Real>& kinetic_potential) override {
        kinetic_potentials.push_back(kinetic_potential);
    }

    /// Every v_τ handed over, in order.
    std::vector<std::vector<Real>> kinetic_potentials;
};

} // namespace q3
