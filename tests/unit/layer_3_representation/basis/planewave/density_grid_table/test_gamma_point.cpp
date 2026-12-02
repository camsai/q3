#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

#include "layer_3_representation/basis/planewave/density_grid_table/gamma_point.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/// The Γ-point table of `silicon`'s half-sphere basis, prepared for its one k-point.
GammaPointPlanewaveDensityGridTable prepared_table(const ConvergedSilicon& silicon) {
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    GammaPointPlanewaveDensityGridTable table(
        silicon.crystal_structure, basis, silicon.planewave().kpoint_grid());
    table.prepare_kpoint(0,
                         basis.number_of_plane_waves_by_kpoint_index(0),
                         basis.g_vector_indices_by_kpoint_index(0));
    return table;
}

/// The largest |real part| and the largest |imaginary part| over `values`.
std::pair<Real, Real> largest_parts(const std::vector<Complex>& values) {
    Real largest_real = 0.0;
    Real largest_imaginary = 0.0;
    for (const Complex& value : values) {
        largest_real = std::max(largest_real, std::abs(value.real()));
        largest_imaginary = std::max(largest_imaginary, std::abs(value.imag()));
    }
    return {largest_real, largest_imaginary};
}

} // namespace

/**
 * On the half sphere of a real orbital, the scatters fill in the other half:
 * ∂_α ψ is real, so its coefficient at −G is the conjugate of the one at G and
 * its transform has no imaginary part; −i∂_α ψ is imaginary, its coefficient at
 * −G is minus the conjugate, and its transform has no real part.
 */
TEST(GammaPointPlanewaveDensityGridTable, PlacesTheMirrorHalfOfARealOrbital) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    ASSERT_TRUE(basis.is_gamma_only());
    const GammaPointPlanewaveDensityGridTable table = prepared_table(silicon);
    const FFTGrid& grid = basis.fft_rho();
    const std::size_t grid_points = static_cast<std::size_t>(grid.total_grid_points());
    const std::vector<int>& g_vector_indices = basis.g_vector_indices_by_kpoint_index(0);

    for (int band_index = 0; band_index < 4; ++band_index) {
        const Complex* coefficients =
            silicon.planewave().quantum_system().wavefunction_band_data(0, band_index);
        for (int direction = 0; direction < 3; ++direction) {
            std::vector<Complex> gradient(grid_points, Complex(0.0, 0.0));
            std::vector<Complex> momentum(grid_points, Complex(0.0, 0.0));
            table.scatter_gradient_component(direction, coefficients, gradient.data());
            table.scatter_momentum_component(direction, coefficients, momentum.data());
            for (int plane_wave = 0; plane_wave < table.number_of_plane_waves(); ++plane_wave) {
                const GVector& g_vector =
                    basis.g_vectors()[g_vector_indices[static_cast<std::size_t>(plane_wave)]];
                const auto stored = static_cast<std::size_t>(grid.g_vector_to_fft_grid_index(
                    g_vector.miller.x, g_vector.miller.y, g_vector.miller.z));
                const auto mirror = static_cast<std::size_t>(grid.g_vector_to_fft_grid_index(
                    -g_vector.miller.x, -g_vector.miller.y, -g_vector.miller.z));
                EXPECT_EQ(gradient[mirror], std::conj(gradient[stored]));
                EXPECT_EQ(momentum[mirror], -std::conj(momentum[stored]));
            }

            grid.inverse_raw(gradient.data());
            grid.inverse_raw(momentum.data());
            const auto [gradient_real, gradient_imaginary] = largest_parts(gradient);
            const auto [momentum_real, momentum_imaginary] = largest_parts(momentum);
            EXPECT_GT(gradient_real, 1e-3) << "band " << band_index << ", direction " << direction;
            EXPECT_LT(gradient_imaginary, 1e-12 * gradient_real);
            EXPECT_GT(momentum_imaginary, 1e-3);
            EXPECT_LT(momentum_real, 1e-12 * momentum_imaginary);
        }
    }
}

/// The read-back is the stored half's alone, as in the whole-sphere table.
TEST(GammaPointPlanewaveDensityGridTable, ReadsBackOnTheStoredHalf) {
    const ConvergedSilicon silicon(1);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const GammaPointPlanewaveDensityGridTable gamma_point_table = prepared_table(silicon);
    FullSpherePlanewaveDensityGridTable whole_sphere_table(
        silicon.crystal_structure, basis, silicon.planewave().kpoint_grid());
    whole_sphere_table.prepare_kpoint(0,
                                      basis.number_of_plane_waves_by_kpoint_index(0),
                                      basis.g_vector_indices_by_kpoint_index(0));
    const std::size_t grid_points = static_cast<std::size_t>(basis.fft_rho().total_grid_points());
    std::vector<Complex> grid_values(grid_points);
    for (std::size_t point = 0; point < grid_points; ++point) {
        grid_values[point] = Complex(0.5 + 0.001 * static_cast<Real>(point % 97), -0.25);
    }

    const auto plane_waves = static_cast<std::size_t>(gamma_point_table.number_of_plane_waves());
    std::vector<Complex> from_gamma_point(plane_waves, Complex(0.0, 0.0));
    std::vector<Complex> from_whole_sphere(plane_waves, Complex(0.0, 0.0));
    gamma_point_table.add_momentum_component(2, grid_values.data(), 0.5, from_gamma_point.data());
    whole_sphere_table.add_momentum_component(2, grid_values.data(), 0.5, from_whole_sphere.data());
    EXPECT_EQ(from_gamma_point, from_whole_sphere);
}
