/**
 * create_planewave_core_kinetic_energy_density(): the core τ the datasets call
 * for, built only for a functional that reads τ.
 */

#include <gtest/gtest.h>
#include <xc.h>

#include <memory>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/libxc.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/libxc.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/factory.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/null.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/von_weizsaecker.hpp"

using namespace q3;

TEST(PlanewaveCoreKineticEnergyDensityFactoryTest, FunctionalOfTheDensityGetsTheNullOneUnbuilt) {
    XC_LibXC pbe(XC_GGA_X_PBE, XC_GGA_C_PBE);
    int builds = 0;
    const std::unique_ptr<PlanewaveCoreKineticEnergyDensity> core =
        create_planewave_core_kinetic_energy_density(pbe, [&builds] {
            builds++;
            return std::make_unique<VonWeizsaeckerPlanewaveCoreKineticEnergyDensity>();
        });
    EXPECT_EQ(builds, 0);
    EXPECT_NE(dynamic_cast<const NullPlanewaveCoreKineticEnergyDensity*>(core.get()), nullptr);
}

TEST(PlanewaveCoreKineticEnergyDensityFactoryTest, FunctionalOfTauGetsWhatIsBuilt) {
    LibXCMetaGGAExchangeCorrelationFunctional r2scan(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    int builds = 0;
    const std::unique_ptr<PlanewaveCoreKineticEnergyDensity> core =
        create_planewave_core_kinetic_energy_density(r2scan, [&builds] {
            builds++;
            return std::make_unique<VonWeizsaeckerPlanewaveCoreKineticEnergyDensity>();
        });
    EXPECT_EQ(builds, 1);
    EXPECT_NE(dynamic_cast<const VonWeizsaeckerPlanewaveCoreKineticEnergyDensity*>(core.get()),
              nullptr);
}
