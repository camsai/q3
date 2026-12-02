#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include "layer_3_representation/basis/planewave/density_grid_table/full_sphere.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/// A k-point of the 2³ mesh away from Γ, where k+G and G differ.
constexpr int kpoint_off_gamma = 1;

/// The table of `silicon`'s whole-sphere basis, prepared for `kpoint_index`.
FullSpherePlanewaveDensityGridTable prepared_table(const ConvergedSilicon& silicon,
                                                   int kpoint_index) {
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    FullSpherePlanewaveDensityGridTable table(
        silicon.crystal_structure, basis, silicon.planewave().kpoint_grid());
    table.prepare_kpoint(kpoint_index,
                         basis.number_of_plane_waves_by_kpoint_index(kpoint_index),
                         basis.g_vector_indices_by_kpoint_index(kpoint_index));
    return table;
}

/// The density-grid point of one plane wave of `kpoint_index`.
int grid_index_of(const PlanewaveBasis& basis, int kpoint_index, int plane_wave) {
    const GVector& g_vector = basis.g_vectors()[basis.g_vector_indices_by_kpoint_index(
        kpoint_index)[static_cast<std::size_t>(plane_wave)]];
    return basis.fft_rho().g_vector_to_fft_grid_index(
        g_vector.miller.x, g_vector.miller.y, g_vector.miller.z);
}

} // namespace

/// k+G is the k-point's Cartesian coordinates plus G, in bohr⁻¹: its square is the basis' |k+G|².
TEST(FullSpherePlanewaveDensityGridTable, TabulatesKPlusGOfEachPlaneWave) {
    const ConvergedSilicon silicon(2);
    ASSERT_FALSE(silicon.planewave().planewave_basis().is_gamma_only());
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const FullSpherePlanewaveDensityGridTable table = prepared_table(silicon, kpoint_off_gamma);
    const std::vector<Real>& k_plus_g_squared =
        basis.kinetic_energy_squared_by_kpoint_index(kpoint_off_gamma);

    ASSERT_EQ(table.number_of_plane_waves(), static_cast<int>(k_plus_g_squared.size()));
    for (int plane_wave = 0; plane_wave < table.number_of_plane_waves(); ++plane_wave) {
        EXPECT_NEAR(table.k_plus_g(plane_wave).norm2(),
                    k_plus_g_squared[static_cast<std::size_t>(plane_wave)],
                    1e-10 * (1.0 + k_plus_g_squared[static_cast<std::size_t>(plane_wave)]))
            << "plane wave " << plane_wave;
    }
}

/**
 * Each plane wave's coefficient goes to the grid point of its G and nowhere
 * else: i(k+G)_α c for ∂_α ψ, (k+G)_α c for −i∂_α ψ.
 */
TEST(FullSpherePlanewaveDensityGridTable, ScattersTheGradientAndMomentumCoefficients) {
    const ConvergedSilicon silicon(2);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const FullSpherePlanewaveDensityGridTable table = prepared_table(silicon, kpoint_off_gamma);
    const Complex* coefficients =
        silicon.planewave().quantum_system().wavefunction_band_data(kpoint_off_gamma, 0);
    const std::size_t grid_points = static_cast<std::size_t>(basis.fft_rho().total_grid_points());

    for (int direction = 0; direction < 3; ++direction) {
        std::vector<Complex> gradient(grid_points, Complex(0.0, 0.0));
        std::vector<Complex> momentum(grid_points, Complex(0.0, 0.0));
        table.scatter_gradient_component(direction, coefficients, gradient.data());
        table.scatter_momentum_component(direction, coefficients, momentum.data());
        std::vector<bool> written(grid_points, false);
        for (int plane_wave = 0; plane_wave < table.number_of_plane_waves(); ++plane_wave) {
            const auto grid_index =
                static_cast<std::size_t>(grid_index_of(basis, kpoint_off_gamma, plane_wave));
            const Real component = table.k_plus_g(plane_wave)[direction];
            EXPECT_EQ(gradient[grid_index], Complex(0.0, component) * coefficients[plane_wave]);
            EXPECT_EQ(momentum[grid_index], component * coefficients[plane_wave]);
            written[grid_index] = true;
        }
        for (std::size_t point = 0; point < grid_points; ++point) {
            if (!written[point]) {
                ASSERT_EQ(gradient[point], Complex(0.0, 0.0)) << "grid point " << point;
                ASSERT_EQ(momentum[point], Complex(0.0, 0.0)) << "grid point " << point;
            }
        }
    }
}

/**
 * The read-back is the adjoint of the momentum scatter: for any coefficients
 * c and grid values w, ⟨scatter(c), w⟩ on the grid equals ⟨c, read-back(w)⟩ on
 * the plane waves.
 */
TEST(FullSpherePlanewaveDensityGridTable, ReadBackIsTheAdjointOfTheMomentumScatter) {
    const ConvergedSilicon silicon(2);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const FullSpherePlanewaveDensityGridTable table = prepared_table(silicon, kpoint_off_gamma);
    const Complex* coefficients =
        silicon.planewave().quantum_system().wavefunction_band_data(kpoint_off_gamma, 1);
    const std::size_t grid_points = static_cast<std::size_t>(basis.fft_rho().total_grid_points());
    std::vector<Complex> grid_values(grid_points);
    for (std::size_t point = 0; point < grid_points; ++point) {
        grid_values[point] = Complex(std::cos(0.37 * static_cast<Real>(point)),
                                     std::sin(0.11 * static_cast<Real>(point)));
    }

    for (int direction = 0; direction < 3; ++direction) {
        std::vector<Complex> scattered(grid_points, Complex(0.0, 0.0));
        table.scatter_momentum_component(direction, coefficients, scattered.data());
        Complex on_the_grid(0.0, 0.0);
        for (std::size_t point = 0; point < grid_points; ++point) {
            on_the_grid += std::conj(scattered[point]) * grid_values[point];
        }

        std::vector<Complex> read_back(static_cast<std::size_t>(table.number_of_plane_waves()),
                                       Complex(0.0, 0.0));
        table.add_momentum_component(direction, grid_values.data(), 1.0, read_back.data());
        Complex on_the_plane_waves(0.0, 0.0);
        for (int plane_wave = 0; plane_wave < table.number_of_plane_waves(); ++plane_wave) {
            on_the_plane_waves += std::conj(coefficients[plane_wave]) *
                                  read_back[static_cast<std::size_t>(plane_wave)];
        }
        EXPECT_NEAR(on_the_grid.real(), on_the_plane_waves.real(), 1e-12);
        EXPECT_NEAR(on_the_grid.imag(), on_the_plane_waves.imag(), 1e-12);
    }
}
