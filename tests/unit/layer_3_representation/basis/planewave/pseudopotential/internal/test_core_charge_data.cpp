#include <gtest/gtest.h>

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/basis/planewave/pseudopotential/init.hpp"
#include "layer_3_representation/basis/planewave/pseudopotential/internal/core_charge_data.hpp"
#include "utils/two_species_projector_system.hpp"

using namespace q3;

/**
 * Default-constructed CoreChargeData should have no nonlinear core correction
 * and an empty reciprocal-space core charge density vector.
 */
TEST(CoreChargeData, DefaultConstruction) {
    CoreChargeData data;
    EXPECT_FALSE(data.has_nonlinear_core_correction());
    EXPECT_TRUE(data.core_charge_density_reciprocal().empty());
}

/**
 * Multiple default-constructed instances should all report no NLCC.
 */
TEST(CoreChargeData, MultipleDefaultInstancesNoNLCC) {
    CoreChargeData data_1;
    CoreChargeData data_2;
    EXPECT_FALSE(data_1.has_nonlinear_core_correction());
    EXPECT_FALSE(data_2.has_nonlinear_core_correction());
    EXPECT_TRUE(data_1.core_charge_density_reciprocal().empty());
    EXPECT_TRUE(data_2.core_charge_density_reciprocal().empty());
}

/**
 * With a core charge, both forms are held: the real-space one is the transform
 * of the reciprocal one, done once, and it integrates to the charge the G = 0
 * coefficient gives.
 */
TEST(CoreChargeData, RealSpaceChargeIsTheTransformOfTheReciprocalOne) {
    const test_support::TwoSpeciesProjectorSystem system;
    const NormConservingPlanewaveBasis& basis = system.pseudopotential_basis();
    ASSERT_TRUE(basis.has_nonlinear_core_correction());
    std::vector<Real> transformed;
    system.planewave_basis.rho_g_to_r(basis.core_charge_density_reciprocal(), transformed);
    ASSERT_FALSE(transformed.empty());
    EXPECT_EQ(basis.core_charge_density_real(), transformed);

    Real on_the_grid = 0.0;
    for (Real value : basis.core_charge_density_real())
        on_the_grid += value;
    const Real cell_volume = system.crystal_structure.cell_volume();
    on_the_grid *=
        cell_volume / static_cast<Real>(system.planewave_basis.fft_rho().total_grid_points());
    const Real from_gamma = basis.core_charge_density_reciprocal()[0].real() * cell_volume;
    EXPECT_GT(from_gamma, 0.1);
    EXPECT_NEAR(on_the_grid, from_gamma, 1e-12 * from_gamma);
}
