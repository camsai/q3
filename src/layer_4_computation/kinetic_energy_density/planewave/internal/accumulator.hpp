#pragma once

/**
 * PlanewaveKineticEnergyDensityAccumulator — the positive-definite kinetic
 * energy density of the occupied Kohn-Sham orbitals on the density grid.
 *
 *     τ_σ(r) = ½ Σ_k w_k Σ_n f_nkσ |∇ψ_nkσ(r)|²
 *
 * The third ingredient of a meta-GGA, beside the density and its gradient. It
 * is in Hartree atomic units -- the ½ is the Hartree kinetic operator -- which
 * is the convention every meta-GGA and every machine-learned functional that
 * reads τ is defined in; its integral over the cell is the orbitals' kinetic
 * energy in Hartree, half of Q3's Rydberg value. The k-point weights and
 * occupations are the ones the charge density is built with, so for an
 * unpolarized run τ is the total over both spins, as the density is.
 *
 * Each occupied band costs three inverse transforms, one per Cartesian
 * component of ∇ψ, whose plane-wave coefficients are i(k+G)·c. The transforms
 * are on the density grid, where |∇ψ|² is represented without aliasing; where
 * each plane wave sits on it, and for a Γ-point basis the other half of the
 * sphere, come from the PlanewaveDensityGridTable the basis needs.
 *
 * This first version handles a density grid held whole by one process, and
 * refuses one distributed over MPI ranks. The result is not symmetrized: with a
 * symmetry-reduced k-point set the caller averages it over the space group
 * exactly as it does the density (PlanewaveBrillouinZoneSumSymmetrizer).
 */

#include <algorithm>
#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "layer_0_core/math/tolerances.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/factory.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/quantum_system/kohn_sham/planewave/init.hpp"

namespace q3 {

/// Builds τ(r) on the density grid from the occupied orbitals.
class PlanewaveKineticEnergyDensityAccumulator {
  public:
    PlanewaveKineticEnergyDensityAccumulator(const PlanewaveBasis& basis,
                                             const Crystal& crystal_structure,
                                             const KPointsGrid& kpoint_grid,
                                             const PlanewaveKohnShamQuantumSystem& quantum_system)
        : basis_(basis)
        , crystal_structure_(crystal_structure)
        , kpoint_grid_(kpoint_grid)
        , quantum_system_(quantum_system)
        , density_grid_table_(
              create_planewave_density_grid_table(crystal_structure, basis, kpoint_grid)) {}

    /**
     * τ per spin channel on the density grid, [spin_index][grid_index], in
     * Hartree per bohr³.
     */
    [[nodiscard]] std::vector<std::vector<Real>> accumulate(int number_of_bands,
                                                            int number_of_spin_components) const {
        const FFTGrid& grid = basis_.fft_rho();
        const int grid_points = grid.total_grid_points();
        if (grid.local_grid_points() != grid_points) {
            throw std::runtime_error(
                "The kinetic energy density is not implemented for a density grid distributed "
                "over MPI ranks; run with one rank per k-point pool.");
        }
        const int number_of_kpoints = kpoint_grid_.number_of_kpoints();
        const Real inverse_cell_volume = 1.0 / crystal_structure_.cell_volume();

        std::vector<std::vector<Real>> kinetic_energy_density(
            static_cast<std::size_t>(number_of_spin_components),
            std::vector<Real>(static_cast<std::size_t>(grid_points), 0.0));
        std::vector<Complex> workspace(
            static_cast<std::size_t>(std::max(grid_points, grid.local_g_space_points())));

        for (int kpoint_state_index = 0;
             kpoint_state_index < number_of_kpoints * number_of_spin_components;
             ++kpoint_state_index) {
            const int spin_index = kpoint_state_index / number_of_kpoints;
            const int kpoint_index = kpoint_state_index % number_of_kpoints;
            const Real kpoint_weight = kpoint_grid_[kpoint_index].weight;
            density_grid_table_->prepare_kpoint(
                kpoint_index,
                basis_.number_of_plane_waves_by_kpoint_index(kpoint_index),
                basis_.g_vector_indices_by_kpoint_index(kpoint_index));

            std::vector<Real>& target =
                kinetic_energy_density[static_cast<std::size_t>(spin_index)];
            for (int band_index = 0; band_index < number_of_bands; ++band_index) {
                const Real occupation =
                    quantum_system_.occupation_by_kpoint_state_index_and_band_index(
                        kpoint_state_index, band_index);
                if (occupation < math::tolerances::occupation_threshold) {
                    continue;
                }
                const Complex* coefficients =
                    quantum_system_.wavefunction_band_data(kpoint_state_index, band_index);
                const Real weight = 0.5 * kpoint_weight * occupation * inverse_cell_volume;

                for (int direction = 0; direction < 3; ++direction) {
                    std::fill(workspace.begin(), workspace.end(), Complex(0.0, 0.0));
                    density_grid_table_->scatter_gradient_component(
                        direction, coefficients, workspace.data());
                    grid.inverse_raw(workspace.data());
                    for (int point = 0; point < grid_points; ++point) {
                        target[static_cast<std::size_t>(point)] +=
                            weight * std::norm(workspace[static_cast<std::size_t>(point)]);
                    }
                }
            }
        }
        return kinetic_energy_density;
    }

  private:
    const PlanewaveBasis& basis_;
    const Crystal& crystal_structure_;
    const KPointsGrid& kpoint_grid_;
    const PlanewaveKohnShamQuantumSystem& quantum_system_;
    /// The density-grid table of the k-point being accumulated, set up again for each one.
    std::unique_ptr<PlanewaveDensityGridTable> density_grid_table_;
};

} // namespace q3
