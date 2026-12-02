#pragma once

/**
 * GPUAssignedPlanewaveKineticPotentialTerm — the kinetic-potential term of the GPU
 * applicator: the serial term, applied to the vectors of a device run once the
 * device has finished writing them.
 *
 * The device applicator keeps its vectors in memory the host can address
 * (managed memory on CUDA and HIP, shared memory on SYCL, unified memory on
 * Apple silicon), and builds H|ψ⟩ with kernels it launches without waiting. A
 * host term reading those vectors, or adding to them, must wait for the kernels
 * already queued: this variant synchronizes the device and then hands the batch
 * to the serial term it holds.
 *
 * It is what lets a functional of the kinetic energy density run on a device
 * today: the −½∇·(v_τ∇ψ) term is applied on the host, by
 * SerialAssignedPlanewaveKineticPotentialTerm, at the cost of a synchronization
 * and the term's own transforms per batch. A device implementation of the term
 * would replace this class without changing the applicator.
 */

#include <memory>
#include <utility>

#include "layer_0_core/execution/gpu/device/init.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_serial.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/init.hpp"

namespace q3 {

/// Wait for the device, then let the serial term read and add to the batch.
class GPUAssignedPlanewaveKineticPotentialTerm : public PlanewaveKineticPotentialTerm {
  public:
    /// Apply `host_term` after synchronizing `device_backend`.
    GPUAssignedPlanewaveKineticPotentialTerm(
        std::shared_ptr<execution::gpu::device::GPUDeviceBackend> device_backend,
        std::unique_ptr<SerialAssignedPlanewaveKineticPotentialTerm> host_term)
        : device_backend_(std::move(device_backend)), host_term_(std::move(host_term)) {}

    /// The host term's own k-point tables; nothing on the device changes.
    void prepare_kpoint(int kpoint_index,
                        int number_of_plane_waves,
                        const std::vector<int>& g_vector_indices) override {
        host_term_->prepare_kpoint(kpoint_index, number_of_plane_waves, g_vector_indices);
    }

    /// Synchronize, then add the host term to each vector's H|ψ⟩.
    void add_to(const Complex* input_wavefunctions,
                Complex* output_hamiltonian_wavefunctions,
                int number_of_vectors) const override {
        device_backend_->synchronize();
        host_term_->add_to(
            input_wavefunctions, output_hamiltonian_wavefunctions, number_of_vectors);
    }

  private:
    std::shared_ptr<execution::gpu::device::GPUDeviceBackend> device_backend_;
    std::unique_ptr<SerialAssignedPlanewaveKineticPotentialTerm> host_term_;
};

} // namespace q3
