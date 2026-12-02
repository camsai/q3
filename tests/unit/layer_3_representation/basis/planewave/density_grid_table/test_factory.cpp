#include <gtest/gtest.h>

#include <memory>

#include "layer_3_representation/basis/planewave/density_grid_table/factory.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

/// The half sphere of a Γ-point basis gets the table that places the mirror half.
TEST(PlanewaveDensityGridTableFactory, AGammaPointBasisGetsTheGammaPointTable) {
    const ConvergedSilicon silicon(1);
    ASSERT_TRUE(silicon.planewave().planewave_basis().is_gamma_only());
    const std::unique_ptr<PlanewaveDensityGridTable> table =
        create_planewave_density_grid_table(silicon.crystal_structure,
                                            silicon.planewave().planewave_basis(),
                                            silicon.planewave().kpoint_grid());
    EXPECT_NE(dynamic_cast<GammaPointPlanewaveDensityGridTable*>(table.get()), nullptr);
}

/// A basis that stores the whole sphere gets the table that places the coefficients alone.
TEST(PlanewaveDensityGridTableFactory, AWholeSphereBasisGetsTheFullSphereTable) {
    const ConvergedSilicon silicon(2);
    ASSERT_FALSE(silicon.planewave().planewave_basis().is_gamma_only());
    const std::unique_ptr<PlanewaveDensityGridTable> table =
        create_planewave_density_grid_table(silicon.crystal_structure,
                                            silicon.planewave().planewave_basis(),
                                            silicon.planewave().kpoint_grid());
    ASSERT_NE(table, nullptr);
    EXPECT_EQ(dynamic_cast<GammaPointPlanewaveDensityGridTable*>(table.get()), nullptr);
}
