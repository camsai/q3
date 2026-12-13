#pragma once

/**
 * radial_function_slope() — s(r) = u'(r) − u(r)/r of a radial function stored
 * r-weighted, u = r·R.
 *
 * s = r R' is the radial factor of ∇(R Y_lm), beside the tangential factor R
 * that goes with ∇_Ω Y_lm / r: the piece a kinetic energy density ½|∇φ|² is
 * built from, for partial waves and core orbitals alike. u' is taken in index
 * space (derivative_in_index_space()), which keeps it accurate near the origin
 * of a logarithmic mesh, where u behaves as a power of r.
 */

#include <vector>

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/types/init.hpp"

namespace q3 {

/**
 * s = u' − u/r on the first `mesh_size` points of `radial_grid`, whose dr/di is
 * `radial_grid_derivative`; `values` is u on those points.
 */
inline std::vector<Real> radial_function_slope(const std::vector<Real>& values,
                                               const std::vector<Real>& radial_grid,
                                               const std::vector<Real>& radial_grid_derivative,
                                               int mesh_size) {
    std::vector<Real> slope = derivative_in_index_space(values, radial_grid_derivative, mesh_size);
    for (int point = 0; point < mesh_size; point++) {
        slope[point] -= values[point] / radial_grid[point];
    }
    return slope;
}

} // namespace q3
