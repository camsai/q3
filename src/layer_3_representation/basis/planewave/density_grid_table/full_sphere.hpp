#pragma once

/**
 * FullSpherePlanewaveDensityGridTable — the density-grid table of a basis that
 * stores every plane wave of the sphere.
 *
 * Nothing is placed but the stored coefficients themselves: i(k+G)_α c for
 * ∂_α ψ, (k+G)_α c for −i∂_α ψ, each at the grid point of its G. A plane wave
 * beyond the grid's Nyquist bound has no grid point and is left out of every
 * scatter and read-back.
 *
 * Chosen by create_planewave_density_grid_table() for a basis that is not a
 * Γ-point half sphere; GammaPointPlanewaveDensityGridTable places its stored
 * half through one of these.
 */

#include <cstddef>
#include <cstdlib>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

/// The density-grid table of a basis that stores the whole plane-wave sphere.
class FullSpherePlanewaveDensityGridTable : public PlanewaveDensityGridTable {
  public:
    /// A table for the plane waves of `planewave_basis`; all three are borrowed.
    FullSpherePlanewaveDensityGridTable(const Crystal& crystal_structure,
                                        const PlanewaveBasis& planewave_basis,
                                        const KPointsGrid& kpoint_grid)
        : crystal_structure_(crystal_structure)
        , planewave_basis_(planewave_basis)
        , kpoint_grid_(kpoint_grid) {}

    /**
     * Tabulate the grid point of each of the k-point's plane waves, given by
     * `g_vector_indices` into the basis' G-vectors, and its k+G in bohr⁻¹. A
     * plane wave beyond the grid's Nyquist bound has no grid point and is left
     * out of every scatter and read-back.
     */
    void prepare_kpoint(int kpoint_index,
                        int number_of_plane_waves,
                        const std::vector<int>& g_vector_indices) override {
        const FFTGrid& grid = planewave_basis_.fft_rho();
        const Real two_pi_over_lattice_parameter =
            crystal_structure_.two_pi_over_lattice_parameter();
        const Vector3D kpoint_cartesian =
            kpoint_grid_.cartesian_coordinates(kpoint_index, crystal_structure_);
        const int half_1 = grid.grid_dimension_1() / 2;
        const int half_2 = grid.grid_dimension_2() / 2;
        const int half_3 = grid.grid_dimension_3() / 2;

        number_of_plane_waves_ = number_of_plane_waves;
        grid_index_of_.assign(static_cast<std::size_t>(number_of_plane_waves), -1);
        k_plus_g_.assign(static_cast<std::size_t>(number_of_plane_waves), Vector3D());
        for (int plane_wave = 0; plane_wave < number_of_plane_waves; ++plane_wave) {
            const GVector& g_vector =
                planewave_basis_
                    .g_vectors()[g_vector_indices[static_cast<std::size_t>(plane_wave)]];
            if (std::abs(g_vector.miller.x) <= half_1 && std::abs(g_vector.miller.y) <= half_2 &&
                std::abs(g_vector.miller.z) <= half_3) {
                grid_index_of_[static_cast<std::size_t>(plane_wave)] =
                    grid.g_vector_to_fft_grid_index(
                        g_vector.miller.x, g_vector.miller.y, g_vector.miller.z);
            }
            k_plus_g_[static_cast<std::size_t>(plane_wave)] =
                (kpoint_cartesian + g_vector.g_cart) * two_pi_over_lattice_parameter;
        }
    }

    /// The plane waves of the prepared k-point.
    [[nodiscard]] int number_of_plane_waves() const override {
        return number_of_plane_waves_;
    }

    /// k+G of one plane wave of the prepared k-point, Cartesian, in bohr⁻¹.
    [[nodiscard]] const Vector3D& k_plus_g(int plane_wave) const override {
        return k_plus_g_[static_cast<std::size_t>(plane_wave)];
    }

    /**
     * Write i(k+G)_α c, the coefficients of the α component of ∇ψ, at the grid
     * points of the plane waves; `grid_values` keeps whatever it holds elsewhere.
     */
    void scatter_gradient_component(int direction,
                                    const Complex* coefficients,
                                    Complex* grid_values) const override {
        for (int plane_wave = 0; plane_wave < number_of_plane_waves_; ++plane_wave) {
            const int grid_index = grid_index_of_[static_cast<std::size_t>(plane_wave)];
            if (grid_index < 0) {
                continue;
            }
            grid_values[grid_index] =
                Complex(0.0, k_plus_g_[static_cast<std::size_t>(plane_wave)][direction]) *
                coefficients[plane_wave];
        }
    }

    /**
     * Write (k+G)_α c, the coefficients of −i∂_α ψ, at the grid points of the
     * plane waves; `grid_values` keeps whatever it holds elsewhere.
     */
    void scatter_momentum_component(int direction,
                                    const Complex* coefficients,
                                    Complex* grid_values) const override {
        for (int plane_wave = 0; plane_wave < number_of_plane_waves_; ++plane_wave) {
            const int grid_index = grid_index_of_[static_cast<std::size_t>(plane_wave)];
            if (grid_index < 0) {
                continue;
            }
            grid_values[grid_index] = k_plus_g_[static_cast<std::size_t>(plane_wave)][direction] *
                                      coefficients[plane_wave];
        }
    }

    /**
     * Add factor · (k+G)_α · grid_values(G) to each plane wave's coefficient:
     * the read-back of scatter_momentum_component(), on the stored plane waves.
     */
    void add_momentum_component(int direction,
                                const Complex* grid_values,
                                Real factor,
                                Complex* coefficients) const override {
        for (int plane_wave = 0; plane_wave < number_of_plane_waves_; ++plane_wave) {
            const int grid_index = grid_index_of_[static_cast<std::size_t>(plane_wave)];
            if (grid_index < 0) {
                continue;
            }
            coefficients[plane_wave] += factor *
                                        k_plus_g_[static_cast<std::size_t>(plane_wave)][direction] *
                                        grid_values[grid_index];
        }
    }

    /// The grid point of each plane wave of the prepared k-point; −1 beyond the grid.
    [[nodiscard]] const std::vector<int>& grid_index_of() const {
        return grid_index_of_;
    }

  private:
    const Crystal& crystal_structure_;
    const PlanewaveBasis& planewave_basis_;
    const KPointsGrid& kpoint_grid_;
    int number_of_plane_waves_{0};
    std::vector<int> grid_index_of_;
    std::vector<Vector3D> k_plus_g_;
};

} // namespace q3
