#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/math/tolerances.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

/// |∇ρ|²/(8ρ), held finite where the density is numerical noise.
TEST(PlanewaveVonWeizsaeckerKineticEnergyDensity, ValueAtAPoint) {
    EXPECT_DOUBLE_EQ(PlanewaveVonWeizsaeckerKineticEnergyDensity::value(0.02, 0.0036),
                     0.0036 / 0.16);
    EXPECT_DOUBLE_EQ(PlanewaveVonWeizsaeckerKineticEnergyDensity::value(0.0, 1e-20),
                     1e-20 / (8.0 * math::tolerances::minimum_electron_density));
}

/// The derivatives are those of the value, by central differences; below the floor ρ has none.
TEST(PlanewaveVonWeizsaeckerKineticEnergyDensity, DerivativesMatchFiniteDifferences) {
    const Real density = 0.05;
    const Vector3D gradient{0.03, -0.02, 0.01};
    const Real step = 1e-6;
    const auto value_at = [](Real at_density, const Vector3D& at_gradient) {
        return PlanewaveVonWeizsaeckerKineticEnergyDensity::value(at_density, at_gradient.norm2());
    };

    const Real density_slope =
        (value_at(density + step, gradient) - value_at(density - step, gradient)) / (2.0 * step);
    EXPECT_NEAR(
        PlanewaveVonWeizsaeckerKineticEnergyDensity::density_derivative(density, gradient.norm2()),
        density_slope,
        1e-8 * std::abs(density_slope));

    for (int direction = 0; direction < 3; ++direction) {
        Vector3D above = gradient;
        Vector3D below = gradient;
        above[direction] += step;
        below[direction] -= step;
        const Real gradient_slope =
            (value_at(density, above) - value_at(density, below)) / (2.0 * step);
        EXPECT_NEAR(
            PlanewaveVonWeizsaeckerKineticEnergyDensity::gradient_derivative_factor(density) *
                gradient[direction],
            gradient_slope,
            1e-8 * std::abs(gradient_slope))
            << "direction " << direction;
    }

    EXPECT_EQ(PlanewaveVonWeizsaeckerKineticEnergyDensity::density_derivative(
                  0.5 * math::tolerances::minimum_electron_density, 1.0),
              0.0);
}

/// A uniform density has no gradient and no von Weizsäcker τ; a crystal's has, and it is positive.
TEST(PlanewaveVonWeizsaeckerKineticEnergyDensity, ValuesOverADensity) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const PlanewaveVonWeizsaeckerKineticEnergyDensity von_weizsaecker(basis,
                                                                      silicon.crystal_structure);
    const auto grid_points = static_cast<std::size_t>(basis.fft_rho().total_grid_points());

    const std::vector<std::vector<Real>> of_uniform =
        von_weizsaecker.values({std::vector<Real>(grid_points, 0.03)});
    for (Real value : of_uniform[0]) {
        ASSERT_NEAR(value, 0.0, 1e-20);
    }

    Real largest = 0.0;
    const std::vector<std::vector<Real>> of_crystal =
        von_weizsaecker.values({silicon.scf_iterator->charge_density_real()});
    for (Real value : of_crystal[0]) {
        ASSERT_GE(value, 0.0);
        largest = std::max(largest, value);
    }
    EXPECT_GT(largest, 1e-3);
}
