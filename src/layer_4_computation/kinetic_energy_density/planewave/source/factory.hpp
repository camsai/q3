#pragma once

/**
 * Factories of the τ source of a run.
 *
 * create_planewave_kinetic_energy_density_source() is where a run asks
 * whether its functional reads the kinetic energy density for its τ source
 * (create_planewave_core_kinetic_energy_density() asks the same for the τ of
 * its core charge). One that does not gets the null source, and with it no τ,
 * no v_τ handed to any solver, no Hamiltonian term and no τ fields in the
 * checkpoint. One that does gets the source offered for it: τ from the
 * orbitals for a self-consistent run, the saved τ and v_τ for a
 * non-self-consistent one, or a refusal where a dataset cannot give its part
 * of τ (RefusingPlanewaveKineticEnergyDensitySource lists the reasons).
 *
 * create_checkpoint_planewave_kinetic_energy_density_source() is the
 * source a non-self-consistent pass offers: the saved fields when the
 * checkpoint carries v_τ, and a refusal when it does not.
 */

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/checkpoint.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/refusing.hpp"

namespace q3 {

/**
 * The null source unless `functional` reads τ; then `offered_source`. An
 * offered source that is dropped is told so, with the functional's name, and
 * may refuse: the source of a checkpoint that carries v_τ does, since the bands
 * of a functional that does not read τ would come from another Hamiltonian than
 * the one the checkpoint's potential converged in.
 */
inline std::unique_ptr<PlanewaveKineticEnergyDensitySource>
create_planewave_kinetic_energy_density_source(
    const XCFunctional& functional,
    std::unique_ptr<PlanewaveKineticEnergyDensitySource> offered_source) {
    if (!functional.reads_kinetic_energy_density()) {
        offered_source->dropped_for_functional_of_the_density(functional.name());
        return std::make_unique<NullPlanewaveKineticEnergyDensitySource>();
    }
    return offered_source;
}

/**
 * The source of a checkpoint's τ and v_τ, [spin][grid point]: the stored
 * fields, or, when the checkpoint carries no v_τ, a source refusing a
 * functional that reads τ. `effective_potential_by_spin` is the checkpoint's
 * V_eff, [spin][grid point], which a saved v_τ must match in spin channels and
 * in grid points (and τ must match v_τ, which the source itself requires): the
 * three were written from one grid, and a field of another length would be
 * read out of bounds. A checkpoint whose fields disagree is refused here,
 * before any solve. The cell and basis are borrowed.
 */
inline std::unique_ptr<PlanewaveKineticEnergyDensitySource>
create_checkpoint_planewave_kinetic_energy_density_source(
    std::vector<std::vector<Real>> kinetic_energy_density_by_spin,
    std::vector<std::vector<Real>> derivative_by_spin,
    const std::vector<std::vector<Real>>& effective_potential_by_spin,
    const Crystal& crystal_structure,
    const PlanewaveBasis& basis) {
    if (derivative_by_spin.empty()) {
        return std::make_unique<RefusingPlanewaveKineticEnergyDensitySource>(
            CheckpointPlanewaveKineticEnergyDensitySource::missing_kinetic_potential_reason());
    }
    if (derivative_by_spin.size() != effective_potential_by_spin.size()) {
        throw std::runtime_error(
            "The checkpoint's kinetic potential v_tau has " +
            std::to_string(derivative_by_spin.size()) +
            " spin channel(s) and its effective potential has " +
            std::to_string(effective_potential_by_spin.size()) +
            ": the checkpoint is malformed. Re-run the self_consistent_field calculation.");
    }
    for (std::size_t spin = 0; spin < derivative_by_spin.size(); ++spin) {
        if (derivative_by_spin[spin].size() != effective_potential_by_spin[spin].size()) {
            throw std::runtime_error(
                "The checkpoint's kinetic potential v_tau covers " +
                std::to_string(derivative_by_spin[spin].size()) + " grid points in spin channel " +
                std::to_string(spin) + " and its effective potential covers " +
                std::to_string(effective_potential_by_spin[spin].size()) +
                ": the checkpoint is malformed. Re-run the self_consistent_field calculation.");
        }
    }
    return std::make_unique<CheckpointPlanewaveKineticEnergyDensitySource>(
        std::move(kinetic_energy_density_by_spin),
        std::move(derivative_by_spin),
        crystal_structure,
        basis);
}

} // namespace q3
