/**
 * The part of a τ derivative only the valence density feels: empty until a
 * core τ fills it.
 */

#include <gtest/gtest.h>

#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"

using namespace q3;

TEST(PlanewaveValenceOnlyDensityDerivative, IsEmptyUntilItHoldsADensityDerivative) {
    PlanewaveValenceOnlyDensityDerivative valence_only;
    EXPECT_TRUE(valence_only.empty());
    valence_only.density_derivative.assign(3, 0.0);
    EXPECT_FALSE(valence_only.empty());
}
