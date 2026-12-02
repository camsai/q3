#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_gpu.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_serial.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/device_with_queued_work.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;
using test_support::DeviceWithQueuedWork;

namespace {

/// A v_τ that varies along the first grid axis, as a real one does.
std::vector<Real> position_dependent_kinetic_potential(const FFTGrid& grid) {
    const int grid_points = grid.total_grid_points();
    std::vector<Real> kinetic_potential(static_cast<std::size_t>(grid_points));
    for (int point = 0; point < grid_points; ++point) {
        const Real phase = constants::two_pi *
                           (point / (grid.grid_dimension_2() * grid.grid_dimension_3())) /
                           grid.grid_dimension_1();
        kinetic_potential[static_cast<std::size_t>(point)] =
            0.8 + 0.3 * std::cos(phase) + 0.1 * std::sin(3.0 * phase);
    }
    return kinetic_potential;
}

/**
 * The device term, handed vectors the device is still writing, waits for the
 * device once per batch and then gives exactly what the serial term gives on
 * the finished vectors.
 */
void expect_device_term_waits_and_matches_the_serial_term(int mesh) {
    const ConvergedSilicon silicon(mesh);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const KPointsGrid& kpoint_grid = silicon.planewave().kpoint_grid();
    const PlanewaveKohnShamQuantumSystem& quantum_system = silicon.planewave().quantum_system();
    const std::vector<Real> kinetic_potential =
        position_dependent_kinetic_potential(basis.fft_rho());
    const int number_of_vectors = 3;

    for (int kpoint_index = 0; kpoint_index < kpoint_grid.number_of_kpoints(); ++kpoint_index) {
        const int plane_waves = basis.number_of_plane_waves_by_kpoint_index(kpoint_index);
        const std::vector<int>& g_vector_indices =
            basis.g_vector_indices_by_kpoint_index(kpoint_index);
        const auto batch_size = static_cast<std::size_t>(number_of_vectors * plane_waves);
        // The finished batch: three bands, and an H|ψ⟩ the device has started on.
        std::vector<Complex> finished_input(batch_size);
        std::vector<Complex> finished_output(batch_size);
        for (int vector_index = 0; vector_index < number_of_vectors; ++vector_index) {
            const Complex* band = quantum_system.wavefunction_band_data(kpoint_index, vector_index);
            for (int plane_wave = 0; plane_wave < plane_waves; ++plane_wave) {
                const auto entry =
                    static_cast<std::size_t>(vector_index * plane_waves + plane_wave);
                finished_input[entry] = band[plane_wave];
                finished_output[entry] = Complex(0.01 * plane_wave, -0.02 * vector_index);
            }
        }

        SerialAssignedPlanewaveKineticPotentialTerm serial_term(
            silicon.crystal_structure, basis, kpoint_grid, kinetic_potential);
        serial_term.prepare_kpoint(kpoint_index, plane_waves, g_vector_indices);
        std::vector<Complex> expected = finished_output;
        serial_term.add_to(finished_input.data(), expected.data(), number_of_vectors);

        const auto device = std::make_shared<DeviceWithQueuedWork>();
        GPUAssignedPlanewaveKineticPotentialTerm device_term(
            device,
            std::make_unique<SerialAssignedPlanewaveKineticPotentialTerm>(
                silicon.crystal_structure, basis, kpoint_grid, kinetic_potential));
        device_term.prepare_kpoint(kpoint_index, plane_waves, g_vector_indices);
        EXPECT_EQ(device->number_of_synchronizations, 0) << "preparing a k-point waits for nothing";

        // Until the device is synchronized, the vectors hold what was there before.
        std::vector<Complex> input(batch_size, Complex(0.0, 0.0));
        std::vector<Complex> output(batch_size, Complex(0.0, 0.0));
        device->queued_work = [&] {
            std::copy(finished_input.begin(), finished_input.end(), input.begin());
            std::copy(finished_output.begin(), finished_output.end(), output.begin());
        };
        device_term.add_to(input.data(), output.data(), number_of_vectors);

        EXPECT_EQ(device->number_of_synchronizations, 1) << "mesh " << mesh;
        EXPECT_EQ(output, expected) << "mesh " << mesh << ", k-point " << kpoint_index;
    }
}

} // namespace

TEST(GPUAssignedPlanewaveKineticPotentialTerm, WaitsForTheDeviceAndMatchesTheSerialTermOnAMesh) {
    expect_device_term_waits_and_matches_the_serial_term(2);
}

TEST(GPUAssignedPlanewaveKineticPotentialTerm, WaitsForTheDeviceAndMatchesTheSerialTermAtGamma) {
    expect_device_term_waits_and_matches_the_serial_term(1);
}
