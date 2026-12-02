#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>

#include "io/input/data.hpp"
#include "io/mean_field_export/record_and_export.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/refusing.hpp"

using namespace q3;

namespace {

/// The input of a run that asked for `mean_field_export`.
InputData input_exporting(const std::string& mean_field_export) {
    InputData input;
    input.mean_field_export = mean_field_export;
    return input;
}

} // namespace

/**
 * What both flavors ask before they export: a run whose kinetic-energy-density
 * source hands the solver v_τ has eigenvalues with a term the exported local
 * V_xc does not hold, and a BerkeleyGW export of it is refused, by the name of
 * the functional. Any source but the null one stands for that term.
 */
TEST(MeanFieldExportRequirement, RefusesBerkeleyGWForAFunctionalThatReadsTau) {
    const RefusingPlanewaveKineticEnergyDensitySource reads_tau("unused");
    try {
        require_exchange_correlation_the_mean_field_export_can_hold(
            input_exporting("berkeleygw"), "tpss", reads_tau.operator_beyond_local_potential());
        FAIL() << "a functional that reads tau must not be exported to BerkeleyGW";
    } catch (const std::runtime_error& refusal) {
        const std::string message = refusal.what();
        EXPECT_NE(message.find("'tpss'"), std::string::npos) << message;
        EXPECT_NE(message.find("berkeleygw"), std::string::npos) << message;
    }
}

/// The null source of a functional of the density: V_xc is the whole operator, and is exported.
TEST(MeanFieldExportRequirement, AcceptsBerkeleyGWForAFunctionalOfTheDensity) {
    const NullPlanewaveKineticEnergyDensitySource no_tau;
    EXPECT_NO_THROW(require_exchange_correlation_the_mean_field_export_can_hold(
        input_exporting("berkeleygw"), "pbe", no_tau.operator_beyond_local_potential()));
}

/// A run that exports nothing is never refused, whatever its functional reads.
TEST(MeanFieldExportRequirement, AcceptsARunThatExportsNothing) {
    const RefusingPlanewaveKineticEnergyDensitySource reads_tau("unused");
    EXPECT_NO_THROW(require_exchange_correlation_the_mean_field_export_can_hold(
        input_exporting("none"), "tpss", reads_tau.operator_beyond_local_potential()));
}
