#pragma once

/**
 * create_planewave_exchange_correlation_density() — the one place that decides
 * whether exchange-correlation sees a core charge.
 *
 * A pseudopotential with a nonlinear core correction adds its core charge to
 * the density exchange-correlation acts on; a run whose datasets carry none
 * reads the valence density as it is. The decision is the core charge itself:
 * an empty one is no core charge, and its variant neither copies the density
 * nor pays for a core share of τ that would come out as exactly zero.
 *
 * What τ a core charge carries is not decided here: the caller passes it in,
 * as the PlanewaveCoreKineticEnergyDensity its datasets call for.
 */

#include <complex>
#include <memory>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/core_corrected.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"

namespace q3 {

/**
 * The density exchange-correlation acts on, for the valence density
 * `charge_density_real` and the core charge `core_charge_density_g` (by global
 * G-vector index; empty when no dataset has one), whose real-space form on the
 * owned grid points is `core_charge_density_real`, carrying the τ
 * `core_kinetic_energy_density` gives it. All three are borrowed for the
 * lifetime of the result; with no core charge that τ is never asked for.
 */
inline std::unique_ptr<PlanewaveExchangeCorrelationDensity>
create_planewave_exchange_correlation_density(
    const PlanewaveBasis& planewave_basis,
    const Crystal& crystal_structure,
    const std::vector<std::vector<Real>>& charge_density_real,
    int number_of_spin_components,
    const std::vector<Complex>& core_charge_density_g,
    const std::vector<Real>& core_charge_density_real,
    const PlanewaveCoreKineticEnergyDensity& core_kinetic_energy_density) {
    if (core_charge_density_g.empty()) {
        return std::make_unique<ValencePlanewaveExchangeCorrelationDensity>(
            planewave_basis, crystal_structure, charge_density_real, number_of_spin_components);
    }
    return std::make_unique<CoreCorrectedPlanewaveExchangeCorrelationDensity>(
        planewave_basis,
        crystal_structure,
        charge_density_real,
        number_of_spin_components,
        core_charge_density_g,
        core_charge_density_real,
        core_kinetic_energy_density);
}

} // namespace q3
