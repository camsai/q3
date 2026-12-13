/**
 * The pieces every one-center evaluation of a gradient builds on: the true
 * density channels, the spherical core's share in L = 0, the channels' radial
 * derivatives, and the dot product of two channels' gradients.
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/paw/one_center/gradient.hpp"

using namespace q3;
using namespace q3::paw_one_center;

namespace {

/// A logarithmic mesh r_i = 0.01 e^{0.05 i} of `mesh_size` points, and its dr/di.
struct LogarithmicMesh {
    explicit LogarithmicMesh(int mesh_size)
        : radial_grid(static_cast<std::size_t>(mesh_size))
        , radial_grid_derivative(static_cast<std::size_t>(mesh_size)) {
        for (int point = 0; point < mesh_size; point++) {
            radial_grid[point] = 0.01 * std::exp(0.05 * point);
            radial_grid_derivative[point] = 0.05 * radial_grid[point];
        }
    }

    std::vector<Real> radial_grid;
    std::vector<Real> radial_grid_derivative;
};

} // namespace

TEST(OneCenterGradientPieces, TrueDensityChannelsDivideByRadiusSquared) {
    const int mesh_size = 20;
    const LogarithmicMesh mesh(mesh_size);
    std::vector<std::vector<Real>> weighted(2, std::vector<Real>(mesh_size));
    for (int point = 0; point < mesh_size; point++) {
        const Real radius = mesh.radial_grid[point];
        weighted[0][point] = radius * radius * 3.0;
        weighted[1][point] = radius * radius * std::exp(-radius);
    }
    const auto channels = true_density_channels(weighted, mesh.radial_grid, mesh_size);
    ASSERT_EQ(channels.size(), 2u);
    for (int point = 0; point < mesh_size; point++) {
        EXPECT_NEAR(channels[0][point], 3.0, 1e-14);
        EXPECT_NEAR(channels[1][point], std::exp(-mesh.radial_grid[point]), 1e-14);
    }
}

TEST(OneCenterGradientPieces, SphericalCoreEntersOnlyTheFirstChannelThroughY00) {
    const int mesh_size = 5;
    std::vector<std::vector<Real>> channels(3, std::vector<Real>(mesh_size, 1.0));
    const std::vector<Real> core_density{0.5, 0.4, 0.3, 0.2, 0.1};
    add_spherical_core_share(channels, core_density, 0.5, mesh_size);
    for (int point = 0; point < mesh_size; point++) {
        // f_00 Y_00 is the density, and Y_00 = 1/√(4π).
        EXPECT_DOUBLE_EQ(channels[0][point],
                         1.0 + 0.5 * core_density[point] * std::sqrt(constants::four_pi));
        EXPECT_DOUBLE_EQ(channels[1][point], 1.0);
        EXPECT_DOUBLE_EQ(channels[2][point], 1.0);
    }
}

TEST(OneCenterGradientPieces, RadialDerivativesAreTakenChannelByChannelInIndexSpace) {
    const int mesh_size = 60;
    const LogarithmicMesh mesh(mesh_size);
    std::vector<std::vector<Real>> channels(2, std::vector<Real>(mesh_size));
    for (int point = 0; point < mesh_size; point++) {
        const Real radius = mesh.radial_grid[point];
        channels[0][point] = std::pow(radius, 1.7);
        channels[1][point] = std::exp(-2.0 * radius);
    }
    const auto derivatives =
        radial_derivatives_of_channels(channels, mesh.radial_grid_derivative, mesh_size);
    ASSERT_EQ(derivatives.size(), 2u);
    for (std::size_t channel = 0; channel < 2; channel++) {
        EXPECT_EQ(
            derivatives[channel],
            derivative_in_index_space(channels[channel], mesh.radial_grid_derivative, mesh_size));
    }
    // A power law is an exponential in the index: the stencil's error is that of the step, 0.05⁴.
    for (int point = 0; point < mesh_size; point++) {
        const Real expected = 1.7 * std::pow(mesh.radial_grid[point], 0.7);
        EXPECT_NEAR(derivatives[0][point], expected, 1e-4 * expected);
    }
}

TEST(OneCenterGradientPieces, DotProductSumsTheRadialAndTangentialParts) {
    GradientAtRadius first;
    first.radial_component = {2.0, -1.0};
    first.tangential = {{1.0, 0.0, 3.0}, {0.5, 0.5, 0.0}};
    GradientAtRadius second;
    second.radial_component = {0.5, 4.0};
    second.tangential = {{-1.0, 2.0, 1.0}, {2.0, -2.0, 7.0}};

    EXPECT_DOUBLE_EQ(gradient_dot_product(first, second, 0), 2.0 * 0.5 + (-1.0 + 0.0 + 3.0));
    EXPECT_DOUBLE_EQ(gradient_dot_product(first, second, 1), -4.0 + (1.0 - 1.0 + 0.0));
    EXPECT_DOUBLE_EQ(gradient_dot_product(first, second, 0),
                     gradient_dot_product(second, first, 0));
    // With itself it is |∇ρ|².
    EXPECT_DOUBLE_EQ(gradient_dot_product(first, first, 0), 4.0 + 1.0 + 9.0);
}
