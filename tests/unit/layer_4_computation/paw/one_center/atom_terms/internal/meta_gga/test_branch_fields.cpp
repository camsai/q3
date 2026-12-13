/**
 * What a branch evaluates a functional of τ from: the true density channels
 * with each spin channel's share of the core, their derivatives, and the
 * core's τ share.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_fields.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "utils/paw_dataset.hpp"

using namespace q3;
using namespace q3::paw_one_center;

TEST(MetaGGAOneCenterBranchFields, SplitTheCoreEquallyBetweenTheSpinChannels) {
    const auto carbon = test_support::load_paw_dataset("C");
    const std::size_t mesh_size = static_cast<std::size_t>(carbon->mesh_size);
    const std::size_t number_of_lm = static_cast<std::size_t>(density_lm_count(*carbon));

    // u_00 = r² · 0.3 in one channel and r² · 0.1 in the other; nothing in any other lm.
    LmChannels up(number_of_lm, std::vector<Real>(mesh_size, 0.0));
    LmChannels down(number_of_lm, std::vector<Real>(mesh_size, 0.0));
    std::vector<Real> core_density(mesh_size);
    std::vector<Real> core_kinetic_energy_density(mesh_size);
    for (std::size_t point = 0; point < mesh_size; point++) {
        const Real radius = carbon->radial_grid[point];
        up[0][point] = 0.3 * radius * radius;
        down[0][point] = 0.1 * radius * radius;
        core_density[point] = std::exp(-radius);
        core_kinetic_energy_density[point] = 2.0 * std::exp(-radius);
    }
    const LmChannels valence_kinetic_energy_density(number_of_lm,
                                                    std::vector<Real>(mesh_size, 0.25));
    const MetaGGAOneCenterBranchFields fields(
        *carbon,
        {&up, &down},
        core_density,
        {&valence_kinetic_energy_density, &valence_kinetic_energy_density},
        core_kinetic_energy_density);

    ASSERT_EQ(fields.channel_values.size(), 2u);
    ASSERT_EQ(fields.channel_derivatives.size(), 2u);
    const Real inverse_y00 = std::sqrt(constants::four_pi);
    for (std::size_t point = 0; point < mesh_size; point += 53) {
        const Real core_share = 0.5 * core_density[point] * inverse_y00;
        EXPECT_NEAR(fields.channel_values[0][0][point], 0.3 + core_share, 1e-13);
        EXPECT_NEAR(fields.channel_values[1][0][point], 0.1 + core_share, 1e-13);
        EXPECT_DOUBLE_EQ(fields.channel_values[0][1][point], 0.0);
        EXPECT_DOUBLE_EQ(fields.core_kinetic_energy_density_share[point],
                         0.5 * core_kinetic_energy_density[point]);
    }
    // The derivatives are those of the channels as they stand, core included.
    EXPECT_EQ(fields.channel_derivatives[0][0],
              derivative_in_index_space(
                  fields.channel_values[0][0], carbon->radial_grid_derivative, carbon->mesh_size));
    // The valence τ is borrowed, not copied.
    ASSERT_EQ(fields.valence_kinetic_energy_density.size(), 2u);
    EXPECT_EQ(fields.valence_kinetic_energy_density[0], &valence_kinetic_energy_density);
}

TEST(MetaGGAOneCenterBranchFields, GiveOneChannelTheWholeCore) {
    const auto carbon = test_support::load_paw_dataset("C");
    const std::size_t mesh_size = static_cast<std::size_t>(carbon->mesh_size);
    const LmChannels nothing(static_cast<std::size_t>(density_lm_count(*carbon)),
                             std::vector<Real>(mesh_size, 0.0));
    const std::vector<Real> core_density(mesh_size, 0.7);
    const std::vector<Real> core_kinetic_energy_density(mesh_size, 1.1);
    const MetaGGAOneCenterBranchFields fields(
        *carbon, {&nothing}, core_density, {&nothing}, core_kinetic_energy_density);
    EXPECT_NEAR(fields.channel_values[0][0][10], 0.7 * std::sqrt(constants::four_pi), 1e-14);
    EXPECT_DOUBLE_EQ(fields.core_kinetic_energy_density_share[10], 1.1);
}
