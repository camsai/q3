#pragma once

/**
 * GammaPointPlanewaveDensityGridTable — the density-grid table of a Γ-point
 * basis, which stores half of the plane-wave sphere.
 *
 * At Γ the orbitals are real, and the basis keeps one G of each ±G pair; the
 * coefficient at −G is the conjugate of the one at G. A field built from such
 * an orbital is real or imaginary, and the half that is not stored follows
 * from the half that is:
 *
 *     ∂_α ψ   is real:       its coefficient at −G is  conj(at G)
 *     −i∂_α ψ is imaginary:  its coefficient at −G is −conj(at G)
 *
 * This variant owns that convention. Each scatter places the stored half
 * through the FullSpherePlanewaveDensityGridTable it holds and then writes the mirror image at −G
 * of every stored plane wave but G = 0, which is its own mirror. The read-back is unchanged: the
 * result is wanted on the stored half only.
 *
 * Chosen by create_planewave_density_grid_table() for a Γ-point basis.
 */

#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/full_sphere.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

/// The density-grid table of a half-sphere Γ-point basis: scatters place the −G half too.
class GammaPointPlanewaveDensityGridTable : public PlanewaveDensityGridTable {
  public:
    /// A table for the plane waves of `planewave_basis`; all three are borrowed.
    GammaPointPlanewaveDensityGridTable(const Crystal& crystal_structure,
                                        const PlanewaveBasis& planewave_basis,
                                        const KPointsGrid& kpoint_grid)
        : planewave_basis_(planewave_basis)
        , stored_half_(crystal_structure, planewave_basis, kpoint_grid) {}

    /// The stored plane waves' grid points and k+G, and where each one's −G sits.
    void prepare_kpoint(int kpoint_index,
                        int number_of_plane_waves,
                        const std::vector<int>& g_vector_indices) override {
        stored_half_.prepare_kpoint(kpoint_index, number_of_plane_waves, g_vector_indices);
        const FFTGrid& grid = planewave_basis_.fft_rho();
        const std::vector<int>& grid_index_of = stored_half_.grid_index_of();
        mirror_images_.clear();
        for (int plane_wave = 0; plane_wave < number_of_plane_waves; ++plane_wave) {
            const int grid_index = grid_index_of[static_cast<std::size_t>(plane_wave)];
            if (grid_index < 0) {
                continue;
            }
            const GVector& g_vector =
                planewave_basis_
                    .g_vectors()[g_vector_indices[static_cast<std::size_t>(plane_wave)]];
            const int mirror_index = grid.g_vector_to_fft_grid_index(
                -g_vector.miller.x, -g_vector.miller.y, -g_vector.miller.z);
            if (mirror_index != grid_index) {
                mirror_images_.emplace_back(grid_index, mirror_index);
            }
        }
    }

    /// The stored plane waves of the prepared k-point.
    [[nodiscard]] int number_of_plane_waves() const override {
        return stored_half_.number_of_plane_waves();
    }

    /// k+G of one stored plane wave of the prepared k-point, Cartesian, in bohr⁻¹.
    [[nodiscard]] const Vector3D& k_plus_g(int plane_wave) const override {
        return stored_half_.k_plus_g(plane_wave);
    }

    /// ∂_α ψ on the stored half, then its conjugate at each −G.
    void scatter_gradient_component(int direction,
                                    const Complex* coefficients,
                                    Complex* grid_values) const override {
        stored_half_.scatter_gradient_component(direction, coefficients, grid_values);
        for (const auto& [stored_index, mirror_index] : mirror_images_) {
            grid_values[mirror_index] = std::conj(grid_values[stored_index]);
        }
    }

    /// −i∂_α ψ on the stored half, then minus its conjugate at each −G.
    void scatter_momentum_component(int direction,
                                    const Complex* coefficients,
                                    Complex* grid_values) const override {
        stored_half_.scatter_momentum_component(direction, coefficients, grid_values);
        for (const auto& [stored_index, mirror_index] : mirror_images_) {
            grid_values[mirror_index] = -std::conj(grid_values[stored_index]);
        }
    }

    /// The read-back on the stored half, which is all the result is wanted on.
    void add_momentum_component(int direction,
                                const Complex* grid_values,
                                Real factor,
                                Complex* coefficients) const override {
        stored_half_.add_momentum_component(direction, grid_values, factor, coefficients);
    }

  private:
    const PlanewaveBasis& planewave_basis_;
    FullSpherePlanewaveDensityGridTable stored_half_;
    /// (grid point of G, grid point of −G) of every stored plane wave but G = 0.
    std::vector<std::pair<int, int>> mirror_images_;
};

} // namespace q3
