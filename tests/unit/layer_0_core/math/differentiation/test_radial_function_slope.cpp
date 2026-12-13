/**
 * radial_function_slope() against an analytic radial function on a
 * logarithmic mesh of the kind datasets use: u = r e^{−r}, whose slope
 * s = u' − u/r is −r e^{−r}.
 */

#include "layer_0_core/math/differentiation/radial_function_slope.hpp"
#include "layer_0_core/types/init.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace q3;

TEST(RadialFunctionSlopeTest, IsTheRadialFactorOfTheGradientOfAnAnalyticFunction) {
    // r_i = e^{x_min + i Δx}/Z with the step and origin UPF datasets use for silicon.
    constexpr int mesh_size = 1200;
    constexpr Real minimum_exponent = -7.0;
    constexpr Real step = 0.0125;
    constexpr Real nuclear_charge = 14.0;
    std::vector<Real> radial_grid(mesh_size);
    std::vector<Real> radial_grid_derivative(mesh_size);
    std::vector<Real> values(mesh_size);
    for (int point = 0; point < mesh_size; point++) {
        radial_grid[point] = std::exp(minimum_exponent + step * point) / nuclear_charge;
        radial_grid_derivative[point] = step * radial_grid[point];
        values[point] = radial_grid[point] * std::exp(-radial_grid[point]);
    }

    const std::vector<Real> slope =
        radial_function_slope(values, radial_grid, radial_grid_derivative, mesh_size);
    ASSERT_EQ(static_cast<int>(slope.size()), mesh_size);
    Real worst = 0.0;
    for (int point = 2; point < mesh_size - 2; point++) {
        const Real expected = -radial_grid[point] * std::exp(-radial_grid[point]);
        worst = std::max(worst, std::abs(slope[point] - expected));
    }
    // Five-point differences in index space: the error is set by Δx⁴, far below 1e-8.
    EXPECT_LT(worst, 1e-8);
}
