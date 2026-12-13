#pragma once

/**
 * create_planewave_core_kinetic_energy_density() — the core τ a run's
 * effective potential calculator is built with.
 *
 * Which τ a core charge carries is the datasets' to say (the least a density
 * can have for a charge that comes with none, the pseudized τ̃_c for PAW), and
 * the run passes how to build it. Whether it is built at all is the
 * functional's: one that reads τ gets it, and any other the null core τ, which
 * nothing asks. So a run whose functional does not read τ builds no core τ and
 * is refused for none, the way create_planewave_kinetic_energy_density_source()
 * gives it the null τ source.
 */

#include <memory>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/null.hpp"

namespace q3 {

/**
 * What `build()` makes, a PlanewaveCoreKineticEnergyDensity, when `functional`
 * reads τ; the null core τ otherwise, without calling `build`.
 */
template <typename Build>
[[nodiscard]] std::unique_ptr<PlanewaveCoreKineticEnergyDensity>
create_planewave_core_kinetic_energy_density(const XCFunctional& functional, const Build& build) {
    if (!functional.reads_kinetic_energy_density()) {
        return std::make_unique<NullPlanewaveCoreKineticEnergyDensity>();
    }
    return build();
}

} // namespace q3
