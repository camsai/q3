#pragma once

/**
 * Factories of the kinetic-potential term of a Hamiltonian applicator.
 *
 * An applicator holds the null term until its solver assigns it a v_τ, and the
 * term that applies that v_τ from then on. Which class each of those is, is
 * decided here, so that an applicator names the interface only: one that
 * applies on the host asks with its crystal, basis and k-points, and one that
 * runs on a device hands over its device backend as well.
 */

#include <memory>
#include <utility>
#include <vector>

#include "layer_0_core/execution/gpu/device/init.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_gpu.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/assigned_serial.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/null.hpp"

namespace q3 {

/// The term of an applicator that was assigned no v_τ: it adds nothing.
[[nodiscard]] inline std::unique_ptr<PlanewaveKineticPotentialTerm>
create_null_planewave_kinetic_potential_term() {
    return std::make_unique<NullPlanewaveKineticPotentialTerm>();
}

/**
 * The term that applies `kinetic_potential`, v_τ of one spin channel on the
 * density grid, on the host.
 */
[[nodiscard]] inline std::unique_ptr<PlanewaveKineticPotentialTerm>
create_assigned_planewave_kinetic_potential_term(const Crystal& crystal_structure,
                                                 const PlanewaveBasis& planewave_basis,
                                                 const KPointsGrid& kpoint_grid,
                                                 std::vector<Real> kinetic_potential) {
    return std::make_unique<SerialAssignedPlanewaveKineticPotentialTerm>(
        crystal_structure, planewave_basis, kpoint_grid, std::move(kinetic_potential));
}

/**
 * The term that applies `kinetic_potential` to the vectors of a run on
 * `device_backend`: the host term, behind a device synchronization.
 */
[[nodiscard]] inline std::unique_ptr<PlanewaveKineticPotentialTerm>
create_assigned_planewave_kinetic_potential_term(
    std::shared_ptr<execution::gpu::device::GPUDeviceBackend> device_backend,
    const Crystal& crystal_structure,
    const PlanewaveBasis& planewave_basis,
    const KPointsGrid& kpoint_grid,
    std::vector<Real> kinetic_potential) {
    return std::make_unique<GPUAssignedPlanewaveKineticPotentialTerm>(
        std::move(device_backend),
        std::make_unique<SerialAssignedPlanewaveKineticPotentialTerm>(
            crystal_structure, planewave_basis, kpoint_grid, std::move(kinetic_potential)));
}

} // namespace q3
