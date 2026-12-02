#pragma once

/**
 * PlanewaveDensityGridTable — where the plane waves of one k-point sit on the
 * density grid, with their k+G.
 *
 * A term that works with ∇ψ in real space, on the density grid where products
 * of two orbitals or of an orbital and a potential are represented without
 * aliasing, needs three things per plane wave of a k-point: the grid point of
 * its G, the Cartesian k+G, and, for the half sphere of a Γ-point basis, the
 * grid point of −G. This class holds them, and places and reads back the
 * coefficients the terms need:
 *
 *     ∂_α ψ   has coefficients  i(k+G)_α c     (scatter_gradient_component)
 *     −i∂_α ψ has coefficients  (k+G)_α c      (scatter_momentum_component)
 *
 * and add_momentum_component() is the read-back that goes with the second, the
 * stored plane waves' (k+G)_α times the grid's coefficient at G.
 *
 * Two tables implement it. FullSpherePlanewaveDensityGridTable serves a basis
 * that stores every plane wave of the sphere; a Γ-point basis stores one G of
 * each ±G pair, and GammaPointPlanewaveDensityGridTable places the other half
 * too. The variant is chosen once, by create_planewave_density_grid_table(),
 * so no user asks which basis it serves.
 *
 * A table is set up for one k-point at a time, by prepare_kpoint(), and reads
 * the density grid of the basis, which must be held whole by this process.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// The plane waves of one k-point on the density grid: grid points and k+G.
class PlanewaveDensityGridTable {
  public:
    virtual ~PlanewaveDensityGridTable() = default;

    /**
     * Tabulate the grid point of each of the k-point's plane waves, given by
     * `g_vector_indices` into the basis' G-vectors, and its k+G in bohr⁻¹.
     */
    virtual void prepare_kpoint(int kpoint_index,
                                int number_of_plane_waves,
                                const std::vector<int>& g_vector_indices) = 0;

    /// The plane waves of the prepared k-point.
    [[nodiscard]] virtual int number_of_plane_waves() const = 0;

    /// k+G of one plane wave of the prepared k-point, Cartesian, in bohr⁻¹.
    [[nodiscard]] virtual const Vector3D& k_plus_g(int plane_wave) const = 0;

    /**
     * Write i(k+G)_α c, the coefficients of the α component of ∇ψ, at the grid
     * points of the plane waves; `grid_values` keeps whatever it holds elsewhere.
     */
    virtual void scatter_gradient_component(int direction,
                                            const Complex* coefficients,
                                            Complex* grid_values) const = 0;

    /**
     * Write (k+G)_α c, the coefficients of −i∂_α ψ, at the grid points of the
     * plane waves; `grid_values` keeps whatever it holds elsewhere.
     */
    virtual void scatter_momentum_component(int direction,
                                            const Complex* coefficients,
                                            Complex* grid_values) const = 0;

    /**
     * Add factor · (k+G)_α · grid_values(G) to each plane wave's coefficient:
     * the read-back of scatter_momentum_component(), on the stored plane waves.
     */
    virtual void add_momentum_component(int direction,
                                        const Complex* grid_values,
                                        Real factor,
                                        Complex* coefficients) const = 0;
};

} // namespace q3
