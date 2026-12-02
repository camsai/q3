/**
 * PlanewaveDensityGradientOperator on silicon's density grid: the gradient of one
 * plane-wave density and the divergence of a plane-wave vector field, against
 * the analytic answers.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "layer_3_representation/basis/planewave/density_gradient_operator.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"

using namespace q3;
using namespace q3::test_support;

namespace {

/**
 * One G-vector of the density grid with cos(G·r) and sin(G·r) on the grid, built
 * from the two coefficients at +G and −G.
 */
struct PlaneWaveMode {
    /// The mode of the `skipped`-th G-vector that has no vanishing Cartesian component.
    PlaneWaveMode(const SiliconDensityGrid& silicon, int skipped) {
        const PlanewaveBasis& basis = silicon.basis;
        const LocalDensityGLayout& layout = basis.local_density_g_layout();
        int plus_entry = -1;
        int minus_entry = -1;
        Vector3D chosen;
        for (int entry = 0; entry < layout.size(); ++entry) {
            const Vector3D candidate = basis.g_vectors()[layout.global_g_indices()[entry]].g_cart;
            if (std::abs(candidate.x) < 0.5 || std::abs(candidate.y) < 0.5 ||
                std::abs(candidate.z) < 0.5) {
                continue;
            }
            if (skipped-- > 0) {
                continue;
            }
            plus_entry = entry;
            chosen = candidate;
            break;
        }
        for (int entry = 0; entry < layout.size() && plus_entry >= 0; ++entry) {
            const Vector3D mirrored = basis.g_vectors()[layout.global_g_indices()[entry]].g_cart;
            if (std::abs(mirrored.x + chosen.x) < 1e-9 && std::abs(mirrored.y + chosen.y) < 1e-9 &&
                std::abs(mirrored.z + chosen.z) < 1e-9) {
                minus_entry = entry;
            }
        }
        if (plus_entry < 0 || minus_entry < 0) {
            throw std::logic_error("The density grid holds no such pair of G-vectors");
        }
        wave_vector = chosen * silicon.crystal.two_pi_over_lattice_parameter();

        // cos(G·r) = ½(e^{iG·r} + e^{−iG·r}); sin(G·r) = −½i(e^{iG·r} − e^{−iG·r}).
        cosine_g.assign(static_cast<std::size_t>(layout.size()), Complex(0.0, 0.0));
        cosine_g[plus_entry] = Complex(0.5, 0.0);
        cosine_g[minus_entry] = Complex(0.5, 0.0);
        std::vector<Complex> sine_g(static_cast<std::size_t>(layout.size()), Complex(0.0, 0.0));
        sine_g[plus_entry] = Complex(0.0, -0.5);
        sine_g[minus_entry] = Complex(0.0, 0.5);
        basis.rho_compact_g_to_r(cosine_g, cosine);
        basis.rho_compact_g_to_r(sine_g, sine);
    }

    Vector3D wave_vector; ///< G in inverse bohr.
    std::vector<Complex> cosine_g;
    std::vector<Real> cosine;
    std::vector<Real> sine;
};

} // namespace

/// The two grid functions the tests compare against are the cosine and sine they claim to be.
TEST(PlanewaveDensityGradientOperator, TheReferenceModeIsAUnitCosineAndSine) {
    const SiliconDensityGrid silicon(1);
    const PlaneWaveMode mode(silicon, 0);
    const std::size_t grid_points =
        static_cast<std::size_t>(silicon.basis.fft_rho().total_grid_points());

    ASSERT_EQ(mode.cosine.size(), grid_points);
    ASSERT_EQ(mode.sine.size(), grid_points);
    // The first grid point is the origin.
    EXPECT_NEAR(mode.cosine[0], 1.0, 1e-13);
    EXPECT_NEAR(mode.sine[0], 0.0, 1e-13);
    Real cosine_squared_sum = 0.0;
    for (std::size_t point = 0; point < grid_points; ++point) {
        ASSERT_NEAR(mode.cosine[point] * mode.cosine[point] + mode.sine[point] * mode.sine[point],
                    1.0,
                    1e-12);
        cosine_squared_sum += mode.cosine[point] * mode.cosine[point];
    }
    EXPECT_NEAR(cosine_squared_sum / static_cast<Real>(grid_points), 0.5, 1e-12);
    EXPECT_GT(mode.wave_vector.norm(), 0.1);
}

/// ∇cos(G·r) = −G sin(G·r), component by component.
TEST(PlanewaveDensityGradientOperator, TheGradientOfACosineIsMinusGTimesTheSine) {
    const SiliconDensityGrid silicon(1);
    const PlanewaveDensityGradientOperator gradient_operator(silicon.basis, silicon.crystal);

    for (int skipped : {0, 3}) {
        const PlaneWaveMode mode(silicon, skipped);
        std::vector<Real> gradient_x;
        std::vector<Real> gradient_y;
        std::vector<Real> gradient_z;
        gradient_operator.compute_density_gradient(
            mode.cosine_g, gradient_x, gradient_y, gradient_z);

        ASSERT_EQ(gradient_x.size(), mode.sine.size());
        ASSERT_EQ(gradient_y.size(), mode.sine.size());
        ASSERT_EQ(gradient_z.size(), mode.sine.size());
        Real largest_component = 0.0;
        for (std::size_t point = 0; point < mode.sine.size(); ++point) {
            ASSERT_NEAR(gradient_x[point], -mode.wave_vector.x * mode.sine[point], 1e-12);
            ASSERT_NEAR(gradient_y[point], -mode.wave_vector.y * mode.sine[point], 1e-12);
            ASSERT_NEAR(gradient_z[point], -mode.wave_vector.z * mode.sine[point], 1e-12);
            largest_component = std::max(largest_component, std::abs(gradient_x[point]));
        }
        EXPECT_GT(largest_component, 0.1);
    }
}

/// A constant density has no gradient.
TEST(PlanewaveDensityGradientOperator, TheGradientOfAConstantVanishes) {
    const SiliconDensityGrid silicon(1);
    const PlanewaveDensityGradientOperator gradient_operator(silicon.basis, silicon.crystal);
    const std::vector<Real> constant(
        static_cast<std::size_t>(silicon.basis.fft_rho().total_grid_points()), 0.7);
    std::vector<Complex> constant_g;
    silicon.basis.rho_r_to_compact_g(constant, constant_g);

    std::vector<Real> gradient_x;
    std::vector<Real> gradient_y;
    std::vector<Real> gradient_z;
    gradient_operator.compute_density_gradient(constant_g, gradient_x, gradient_y, gradient_z);

    ASSERT_EQ(gradient_x.size(), constant.size());
    for (std::size_t point = 0; point < constant.size(); ++point) {
        ASSERT_NEAR(gradient_x[point], 0.0, 1e-13);
        ASSERT_NEAR(gradient_y[point], 0.0, 1e-13);
        ASSERT_NEAR(gradient_z[point], 0.0, 1e-13);
    }
}

/**
 * For F = a cos(G·r) + b sin(G'·r) with constant vectors a and b,
 * ∇·F = −(a·G) sin(G·r) + (b·G') cos(G'·r), and the operator subtracts it from
 * the potential it is given.
 */
TEST(PlanewaveDensityGradientOperator, SubtractsTheAnalyticDivergenceFromThePotential) {
    const SiliconDensityGrid silicon(1);
    const PlanewaveDensityGradientOperator gradient_operator(silicon.basis, silicon.crystal);
    const PlaneWaveMode first(silicon, 0);
    const PlaneWaveMode second(silicon, 3);
    const Vector3D first_amplitude{0.3, -0.7, 1.1};
    const Vector3D second_amplitude{-0.4, 0.2, 0.9};
    const std::size_t grid_points = first.cosine.size();

    std::vector<Real> field_x(grid_points);
    std::vector<Real> field_y(grid_points);
    std::vector<Real> field_z(grid_points);
    std::vector<Real> potential(grid_points);
    for (std::size_t point = 0; point < grid_points; ++point) {
        field_x[point] =
            first_amplitude.x * first.cosine[point] + second_amplitude.x * second.sine[point];
        field_y[point] =
            first_amplitude.y * first.cosine[point] + second_amplitude.y * second.sine[point];
        field_z[point] =
            first_amplitude.z * first.cosine[point] + second_amplitude.z * second.sine[point];
        potential[point] = 0.25 + 0.5 * first.sine[point];
    }
    const std::vector<Real> potential_before = potential;

    gradient_operator.subtract_gradient_divergence(field_x, field_y, field_z, potential);

    const Real first_projection = first_amplitude.x * first.wave_vector.x +
                                  first_amplitude.y * first.wave_vector.y +
                                  first_amplitude.z * first.wave_vector.z;
    const Real second_projection = second_amplitude.x * second.wave_vector.x +
                                   second_amplitude.y * second.wave_vector.y +
                                   second_amplitude.z * second.wave_vector.z;
    ASSERT_GT(std::abs(first_projection), 0.01);
    ASSERT_GT(std::abs(second_projection), 0.01);
    for (std::size_t point = 0; point < grid_points; ++point) {
        const Real divergence =
            -first_projection * first.sine[point] + second_projection * second.cosine[point];
        ASSERT_NEAR(potential[point], potential_before[point] - divergence, 1e-12)
            << "grid point " << point;
    }
}

/// A uniform field has no divergence: the potential comes back as it went in.
TEST(PlanewaveDensityGradientOperator, AUniformFieldLeavesThePotentialAlone) {
    const SiliconDensityGrid silicon(1);
    const PlanewaveDensityGradientOperator gradient_operator(silicon.basis, silicon.crystal);
    const std::size_t grid_points =
        static_cast<std::size_t>(silicon.basis.fft_rho().total_grid_points());
    const std::vector<Real> uniform_x(grid_points, 0.3);
    const std::vector<Real> uniform_y(grid_points, -1.2);
    const std::vector<Real> uniform_z(grid_points, 2.0);
    std::vector<Real> potential = silicon.valence_density[0];

    gradient_operator.subtract_gradient_divergence(uniform_x, uniform_y, uniform_z, potential);

    for (std::size_t point = 0; point < grid_points; ++point) {
        ASSERT_NEAR(potential[point], silicon.valence_density[0][point], 1e-13);
    }
}
