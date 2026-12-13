/**
 * The angular tables of a species' one-center context: the quadrature of the
 * order asked for with the density's harmonics on it, and the harmonics'
 * gradients only once they are asked for.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/paw/one_center/angular_grid.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"
#include "utils/paw_dataset.hpp"

using namespace q3;
using namespace q3::paw_one_center;

TEST(SpeciesOneCenterContext, AngularTablesHoldEveryDensityHarmonicOnTheQuadratureAskedFor) {
    const auto carbon = test_support::load_paw_dataset("C");
    SpeciesOneCenterContext context;
    context.pseudopotential = carbon.get();
    const int order = 2 * maximum_partial_wave_angular_momentum(*carbon) + 1;
    context.build_angular_tables(order);

    ASSERT_EQ(context.angular_grid.size(), build_angular_grid(order).size());
    ASSERT_EQ(context.harmonics.size(), context.angular_grid.size());
    const std::size_t number_of_lm = static_cast<std::size_t>(density_lm_count(*carbon));
    for (const auto& harmonics_at_point : context.harmonics) {
        ASSERT_EQ(harmonics_at_point.size(), number_of_lm);
        EXPECT_NEAR(harmonics_at_point[0], 1.0 / std::sqrt(constants::four_pi), 1e-14);
    }
    // Nothing differentiates on the sphere until a variant says it does.
    EXPECT_TRUE(context.harmonic_gradients.empty());
}

TEST(SpeciesOneCenterContext, HarmonicGradientsCoverTheSameQuadratureAndHarmonics) {
    const auto carbon = test_support::load_paw_dataset("C");
    SpeciesOneCenterContext context;
    context.pseudopotential = carbon.get();
    context.build_angular_tables(2 * maximum_partial_wave_angular_momentum(*carbon) + 1);
    context.build_harmonic_gradients();

    ASSERT_EQ(context.harmonic_gradients.size(), context.angular_grid.size());
    const std::size_t number_of_lm = static_cast<std::size_t>(density_lm_count(*carbon));
    for (const auto& gradients_at_point : context.harmonic_gradients) {
        ASSERT_EQ(gradients_at_point.size(), number_of_lm);
        // Y_00 is constant on the sphere.
        for (int axis = 0; axis < 3; axis++) {
            EXPECT_NEAR(gradients_at_point[0][axis], 0.0, 1e-14);
        }
    }
}
