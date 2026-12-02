/**
 * The factories of an applicator's kinetic-potential term: which term each one
 * hands back, told by what the term does.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_serial.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/device_with_queued_work.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/factory.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using namespace q3::test_support;

namespace {

/// A v_τ that varies along the first grid direction, so that the product on the grid matters.
std::vector<Real> position_dependent_kinetic_potential(const FFTGrid& grid) {
    const int grid_points = grid.total_grid_points();
    std::vector<Real> kinetic_potential(grid_points);
    for (int point = 0; point < grid_points; ++point) {
        const Real phase = constants::two_pi *
                           (point / (grid.grid_dimension_2() * grid.grid_dimension_3())) /
                           grid.grid_dimension_1();
        kinetic_potential[point] = 0.8 + 0.3 * std::cos(phase) + 0.1 * std::sin(3.0 * phase);
    }
    return kinetic_potential;
}

} // namespace

/// The null factory's term leaves H|ψ⟩ exactly as it found it.
TEST(PlanewaveKineticPotentialTermFactory, TheNullTermAddsNothing) {
    const std::unique_ptr<PlanewaveKineticPotentialTerm> term =
        create_null_planewave_kinetic_potential_term();
    ASSERT_NE(term, nullptr);
    term->prepare_kpoint(0, 2, {0, 1});
    const std::vector<Complex> input = {Complex(1.0, 2.0), Complex(-0.5, 0.25)};
    std::vector<Complex> output = {Complex(3.0, -1.0), Complex(0.5, 0.5)};
    const std::vector<Complex> before = output;
    term->add_to(input.data(), output.data(), 1);
    EXPECT_EQ(output, before);
}

/// The serial factory's term adds what SerialAssignedPlanewaveKineticPotentialTerm adds.
TEST(PlanewaveKineticPotentialTermFactory, TheSerialAssignedTermIsTheSerialClass) {
    const ConvergedSilicon silicon(2);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const PlanewaveKohnShamQuantumSystem& quantum_system = silicon.planewave().quantum_system();
    const std::vector<Real> kinetic_potential =
        position_dependent_kinetic_potential(basis.fft_rho());

    const std::unique_ptr<PlanewaveKineticPotentialTerm> from_factory =
        create_assigned_planewave_kinetic_potential_term(
            silicon.crystal_structure, basis, silicon.kpoint_grid, kinetic_potential);
    ASSERT_NE(from_factory, nullptr);
    SerialAssignedPlanewaveKineticPotentialTerm direct(
        silicon.crystal_structure, basis, silicon.kpoint_grid, kinetic_potential);

    const Complex starting_value(0.25, -0.5);
    for (int kpoint_index = 0; kpoint_index < silicon.kpoint_grid.number_of_kpoints();
         ++kpoint_index) {
        const int plane_waves = basis.number_of_plane_waves_by_kpoint_index(kpoint_index);
        from_factory->prepare_kpoint(
            kpoint_index, plane_waves, basis.g_vector_indices_by_kpoint_index(kpoint_index));
        direct.prepare_kpoint(
            kpoint_index, plane_waves, basis.g_vector_indices_by_kpoint_index(kpoint_index));
        const Complex* coefficients = quantum_system.wavefunction_band_data(kpoint_index, 1);
        std::vector<Complex> factory_result(plane_waves, starting_value);
        std::vector<Complex> direct_result(plane_waves, starting_value);
        from_factory->add_to(coefficients, factory_result.data(), 1);
        direct.add_to(coefficients, direct_result.data(), 1);

        EXPECT_EQ(factory_result, direct_result) << "k-point " << kpoint_index;
        // The term did add something: the comparison is not of two untouched vectors.
        Real largest_change = 0.0;
        for (const Complex& value : factory_result) {
            largest_change = std::max(largest_change, std::abs(value - starting_value));
        }
        EXPECT_GT(largest_change, 1e-6) << "k-point " << kpoint_index;
    }
}

/**
 * The device factory's term is the GPU class: it waits for the device once per
 * batch, and then adds exactly what the host factory's term adds.
 */
TEST(PlanewaveKineticPotentialTermFactory, TheDeviceAssignedTermIsTheGPUClassMatchingTheHostTerm) {
    const ConvergedSilicon silicon(2);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    const PlanewaveKohnShamQuantumSystem& quantum_system = silicon.planewave().quantum_system();
    const std::vector<Real> kinetic_potential =
        position_dependent_kinetic_potential(basis.fft_rho());

    const auto device = std::make_shared<DeviceWithQueuedWork>();
    const std::unique_ptr<PlanewaveKineticPotentialTerm> device_term =
        create_assigned_planewave_kinetic_potential_term(
            device, silicon.crystal_structure, basis, silicon.kpoint_grid, kinetic_potential);
    ASSERT_NE(device_term, nullptr);
    EXPECT_NE(dynamic_cast<const GPUAssignedPlanewaveKineticPotentialTerm*>(device_term.get()),
              nullptr);
    const std::unique_ptr<PlanewaveKineticPotentialTerm> host_term =
        create_assigned_planewave_kinetic_potential_term(
            silicon.crystal_structure, basis, silicon.kpoint_grid, kinetic_potential);
    ASSERT_NE(host_term, nullptr);

    const Complex starting_value(0.25, -0.5);
    const int number_of_kpoints = silicon.kpoint_grid.number_of_kpoints();
    for (int kpoint_index = 0; kpoint_index < number_of_kpoints; ++kpoint_index) {
        const int plane_waves = basis.number_of_plane_waves_by_kpoint_index(kpoint_index);
        device_term->prepare_kpoint(
            kpoint_index, plane_waves, basis.g_vector_indices_by_kpoint_index(kpoint_index));
        host_term->prepare_kpoint(
            kpoint_index, plane_waves, basis.g_vector_indices_by_kpoint_index(kpoint_index));
        const Complex* coefficients = quantum_system.wavefunction_band_data(kpoint_index, 1);
        std::vector<Complex> device_result(plane_waves, starting_value);
        std::vector<Complex> host_result(plane_waves, starting_value);
        device_term->add_to(coefficients, device_result.data(), 1);
        host_term->add_to(coefficients, host_result.data(), 1);

        EXPECT_EQ(device_result, host_result) << "k-point " << kpoint_index;
        EXPECT_EQ(device->number_of_synchronizations, kpoint_index + 1)
            << "k-point " << kpoint_index;
        // The term did add something: the comparison is not of two untouched vectors.
        Real largest_change = 0.0;
        for (const Complex& value : device_result) {
            largest_change = std::max(largest_change, std::abs(value - starting_value));
        }
        EXPECT_GT(largest_change, 1e-6) << "k-point " << kpoint_index;
    }
}
