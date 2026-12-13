/**
 * The effective potential calculator every kind of dataset runs with: it is
 * built with the kinetic energy density its core charge carries, and refuses
 * to be built without one.
 */

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <utility>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/effective_potential/planewave/pseudopotential/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/null.hpp"

using namespace q3;

namespace {

/// The calculator for silicon's grid with a uniform core charge and `core_kinetic_energy_density`.
std::unique_ptr<PseudopotentialPlanewaveEffectivePotentialCalculator>
build_calculator(const test_support::SiliconDensityGrid& silicon,
                 const XCFunctional& functional,
                 const execution::PlanewaveSerialExecutionPolicy& policy,
                 std::unique_ptr<PlanewaveCoreKineticEnergyDensity> core_kinetic_energy_density) {
    return std::make_unique<PseudopotentialPlanewaveEffectivePotentialCalculator>(
        silicon.basis,
        silicon.crystal,
        functional,
        policy,
        silicon.core_charge_density_g,
        silicon.core_charge_density_real,
        std::move(core_kinetic_energy_density));
}

} // namespace

TEST(PseudopotentialPlanewaveEffectivePotentialCalculator, RefusesToBeBuiltWithoutACoreTau) {
    test_support::SiliconDensityGrid silicon(1);
    silicon.add_uniform_core_charge(0.002);
    const execution::PlanewaveSerialExecutionPolicy policy;
    const auto perdew_zunger = XCFunctionalFactory::create("PZ", 1);

    EXPECT_THROW(build_calculator(silicon, *perdew_zunger, policy, nullptr), std::invalid_argument);
    EXPECT_NO_THROW(build_calculator(silicon,
                                     *perdew_zunger,
                                     policy,
                                     std::make_unique<NullPlanewaveCoreKineticEnergyDensity>()));
}
