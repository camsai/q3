#pragma once

/**
 * fit_least_squares_parabola() — the parabola c0 + c1 z + c2 z² closest, in
 * the least-squares sense, to a set of points (z_k, y_k).
 *
 * For a slope and curvature read off data that is smooth only to its last few
 * digits: a second difference on a fine grid multiplies that noise by the
 * inverse square of the spacing, where a fit through a window of points
 * averages it. The normal equations
 *
 *     | S0 S1 S2 | | c0 |   | M0 |
 *     | S1 S2 S3 | | c1 | = | M1 |,   S_n = Σ z_k^n,  M_n = Σ z_k^n y_k,
 *     | S2 S3 S4 | | c2 |   | M2 |
 *
 * are solved by Cramer's rule; keep the z_k of order one (scale them to the
 * window) so the system stays well conditioned.
 */

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/**
 * {c0, c1, c2} of the least-squares parabola through `ordinates` at
 * `abscissae`. Refuses unpaired values, and fewer than three distinct
 * abscissae, which do not determine a parabola.
 */
inline std::array<Real, 3> fit_least_squares_parabola(const std::vector<Real>& abscissae,
                                                      const std::vector<Real>& ordinates) {
    if (abscissae.size() != ordinates.size() || abscissae.size() < 3) {
        throw std::invalid_argument(
            "A least-squares parabola needs at least three points, each with an abscissa and an "
            "ordinate.");
    }
    // A determinant below this share of the diagonal's product is a singular system.
    constexpr Real singular_determinant_share = 1e-12;
    std::array<Real, 5> power_sums{0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<Real, 3> moment_sums{0.0, 0.0, 0.0};
    for (std::size_t point = 0; point < abscissae.size(); point++) {
        Real power = 1.0;
        for (std::size_t order = 0; order < power_sums.size(); order++) {
            power_sums[order] += power;
            if (order < moment_sums.size()) {
                moment_sums[order] += power * ordinates[point];
            }
            power *= abscissae[point];
        }
    }
    const Real determinant =
        power_sums[0] * (power_sums[2] * power_sums[4] - power_sums[3] * power_sums[3]) -
        power_sums[1] * (power_sums[1] * power_sums[4] - power_sums[3] * power_sums[2]) +
        power_sums[2] * (power_sums[1] * power_sums[3] - power_sums[2] * power_sums[2]);
    /**
     * The normal matrix is a Gram matrix, so its determinant is positive when
     * three or more abscissae differ and zero, to rounding, when fewer do; it
     * is measured against the product of the diagonal, its own scale.
     */
    if (!(determinant >
          singular_determinant_share * power_sums[0] * power_sums[2] * power_sums[4])) {
        throw std::invalid_argument(
            "A least-squares parabola needs at least three distinct abscissae; these give a "
            "singular system.");
    }
    const Real constant_coefficient =
        (moment_sums[0] * (power_sums[2] * power_sums[4] - power_sums[3] * power_sums[3]) -
         power_sums[1] * (moment_sums[1] * power_sums[4] - power_sums[3] * moment_sums[2]) +
         power_sums[2] * (moment_sums[1] * power_sums[3] - power_sums[2] * moment_sums[2])) /
        determinant;
    const Real linear_coefficient =
        (power_sums[0] * (moment_sums[1] * power_sums[4] - power_sums[3] * moment_sums[2]) -
         moment_sums[0] * (power_sums[1] * power_sums[4] - power_sums[3] * power_sums[2]) +
         power_sums[2] * (power_sums[1] * moment_sums[2] - moment_sums[1] * power_sums[2])) /
        determinant;
    const Real quadratic_coefficient =
        (power_sums[0] * (power_sums[2] * moment_sums[2] - moment_sums[1] * power_sums[3]) -
         power_sums[1] * (power_sums[1] * moment_sums[2] - moment_sums[1] * power_sums[2]) +
         moment_sums[0] * (power_sums[1] * power_sums[3] - power_sums[2] * power_sums[2])) /
        determinant;
    return {constant_coefficient, linear_coefficient, quadratic_coefficient};
}

} // namespace q3
