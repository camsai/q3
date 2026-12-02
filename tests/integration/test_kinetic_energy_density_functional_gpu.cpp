#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "layer_4_computation/charge_density/planewave/internal/accumulator_gpu.hpp"
#include "layer_4_computation/diagonalizer/planewave/davidson_gpu.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/kinetic_test_functionals.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/init.hpp"
#include "utils/converged_silicon.hpp"
#include "utils/gpu_blas_cpu_backed.hpp"
#include "utils/gpu_device_backend_cpu_backed.hpp"
#include "utils/gpu_eigensolver_cpu_backed.hpp"
#include "utils/gpu_fft_grid_cpu_backed.hpp"

using namespace q3;
using test_support::ConvergedSilicon;
using test_support::CPUBackedGPUBLAS;
using test_support::CPUBackedGPUDeviceBackend;
using test_support::CPUBackedGPUEigensolver;
using test_support::CPUBackedGPUFFTGrid;

/**
 * ── A functional of τ on the device path ───────────────────────────────────
 *
 * The device eigensolver's applicator used to refuse a kinetic potential. It
 * now applies −½∇·(v_τ∇ψ) through the host term, after waiting for the kernels
 * it has queued. Run on the host stand-ins for a device -- the path the GPU
 * entry points build, with every vendor call answered on the CPU -- the SCF
 * must converge to the energy the host path gives.
 */

namespace {

/// Perdew-Zunger plus E = 0.3 ∫ τ (1 + 20 ρ) d³r in Hartree: a position-dependent v_τ.
const std::string coupled_kinetic_functional = "pz_plus_coupled_kinetic:0.3";

/// The host stand-ins for a device, and the device eigensolver and density built on them.
class DeviceStandIns {
  public:
    /// Give `iterator` the device eigensolver and the device charge-density accumulator.
    void install_on(PlanewaveKohnShamSCFIterator& iterator) {
        iterator.set_diagonalizer(std::make_unique<GPUPlanewaveDavidsonDiagonalizer>(
            PlanewaveDavidsonDiagonalizer::default_serial_execution_policy,
            device_blas_,
            &device_transform_,
            device_eigensolver_,
            device_backend_));
        const gpu::GPUFFTGrid& device_transform = device_transform_;
        std::shared_ptr<execution::gpu::device::GPUDeviceBackend> device_backend = device_backend_;
        iterator.set_charge_density_accumulator_factory(
            [&device_transform,
             device_backend](const PlanewaveBasis& basis,
                             const KPointsGrid& kpoint_grid,
                             const PlanewaveKohnShamQuantumSystem& quantum_system) {
                return std::make_unique<GPUPlanewaveChargeDensityAccumulator>(
                    basis, kpoint_grid, quantum_system, device_transform, device_backend);
            });
    }

  private:
    std::shared_ptr<CPUBackedGPUDeviceBackend> device_backend_ =
        std::make_shared<CPUBackedGPUDeviceBackend>();
    CPUBackedGPUBLAS device_blas_{device_backend_};
    CPUBackedGPUEigensolver device_eigensolver_{device_backend_};
    CPUBackedGPUFFTGrid device_transform_{device_backend_};
};

} // namespace

TEST(KineticEnergyDensityFunctionalDevice, TheDevicePathReproducesTheHostEnergy) {
    test_support::register_kinetic_functionals();
    // A mesh, and a single Γ point on the half sphere, where the device applicator packs bands.
    for (int mesh : {2, 1}) {
        const ConvergedSilicon host(mesh, coupled_kinetic_functional, 1.0e-10, 8);
        DeviceStandIns device_stand_ins;
        const ConvergedSilicon device(mesh,
                                      coupled_kinetic_functional,
                                      1.0e-10,
                                      8,
                                      [&device_stand_ins](PlanewaveKohnShamSCFIterator& iterator) {
                                          device_stand_ins.install_on(iterator);
                                      });
        ASSERT_TRUE(host.scf_iterator->is_converged()) << "mesh " << mesh;
        ASSERT_TRUE(device.scf_iterator->is_converged()) << "mesh " << mesh;
        EXPECT_NEAR(device.scf_iterator->total_energy(), host.scf_iterator->total_energy(), 1e-8)
            << "mesh " << mesh;
        RecordProperty("device_minus_host_mesh_" + std::to_string(mesh),
                       std::to_string(device.scf_iterator->total_energy() -
                                      host.scf_iterator->total_energy()));
    }
}
