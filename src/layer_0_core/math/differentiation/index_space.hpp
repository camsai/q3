#pragma once

/**
 * Derivative of a function tabulated on a non-uniform grid, taken in index space.
 *
 * The grid is given by its measure dx/di at every point, as a radial mesh
 * tabulates it. The function is differentiated with respect to the index, by
 * five-point differences, and divided by that measure.
 *
 * Differentiating in index space is what makes this safe on a logarithmic
 * mesh: a power law x^γ is an exponential in the index, so the stencil sees a
 * smooth function even where the function itself has a cusp-like profile.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/**
 * df/dx at every grid point: five-point central differences in the index
 * divided by `measures`, dx/di, with one-sided fourth-order stencils at the
 * two points nearest each end. Zeros for fewer than six points, the fewest
 * the one-sided stencil of the second point fits in.
 */
inline std::vector<Real> derivative_in_index_space(const std::vector<Real>& values,
                                                   const std::vector<Real>& measures,
                                                   int mesh_size) {
    std::vector<Real> derivative(mesh_size, 0.0);
    if (mesh_size < 6)
        return derivative;

    for (int index = 2; index < mesh_size - 2; index++) {
        Real index_derivative = (values[index - 2] - 8.0 * values[index - 1] +
                                 8.0 * values[index + 1] - values[index + 2]) /
                                12.0;
        derivative[index] = index_derivative / measures[index];
    }
    // One-sided fourth-order stencils at the four boundary points.
    auto forward = [&](int index) {
        return (-25.0 * values[index] + 48.0 * values[index + 1] - 36.0 * values[index + 2] +
                16.0 * values[index + 3] - 3.0 * values[index + 4]) /
               12.0;
    };
    auto backward = [&](int index) {
        return (25.0 * values[index] - 48.0 * values[index - 1] + 36.0 * values[index - 2] -
                16.0 * values[index - 3] + 3.0 * values[index - 4]) /
               12.0;
    };
    derivative[0] = forward(0) / measures[0];
    derivative[1] = forward(1) / measures[1];
    derivative[mesh_size - 1] = backward(mesh_size - 1) / measures[mesh_size - 1];
    derivative[mesh_size - 2] = backward(mesh_size - 2) / measures[mesh_size - 2];
    return derivative;
}

} // namespace q3
