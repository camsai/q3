/**
 * What the meta-GGA one-center terms keep of a species, and the τ part of D
 * integrated against its pair functions.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/species_context_fixture.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/species_terms.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "utils/paw_dataset.hpp"

using namespace q3;
using namespace q3::paw_one_center;

TEST(MetaGGAOneCenterSpeciesTerms, KeepsTheCoreDensitiesOnTheWholeMeshAndTheCoreTau) {
    const auto carbon = test_support::load_paw_dataset("C");
    MetaGGAOneCenterSpeciesTerms species(*carbon);
    const std::size_t mesh_size = static_cast<std::size_t>(carbon->mesh_size);
    EXPECT_EQ(species.all_electron_core_density().size(), mesh_size);
    EXPECT_EQ(species.pseudo_core_density().size(), mesh_size);
    EXPECT_EQ(species.core_kinetic_energy_density().all_electron().size(), mesh_size);
    EXPECT_EQ(species.pair_functions().mesh_size(), carbon->mesh_size);

    EXPECT_DOUBLE_EQ(species.core_exchange_correlation_energy(), 0.0);
    species.set_core_exchange_correlation_energy(-4.25);
    EXPECT_DOUBLE_EQ(species.core_exchange_correlation_energy(), -4.25);
}

TEST(MetaGGAOneCenterSpeciesTerms, TauPartOfDIsZeroWithoutAPotentialAndSymmetricWithOne) {
    const auto carbon = test_support::load_paw_dataset("C");
    const SpeciesOneCenterContext context = test_support::carbon_species_context(*carbon);
    const MetaGGAOneCenterSpeciesTerms species(*carbon);
    const std::size_t mesh_size = static_cast<std::size_t>(carbon->mesh_size);
    const std::size_t number_of_lm = static_cast<std::size_t>(density_lm_count(*carbon));
    const std::size_t number_of_channels = static_cast<std::size_t>(context.expansion.size());

    const LmChannels no_potential(number_of_lm, std::vector<Real>(mesh_size, 0.0));
    std::vector<Real> d_matrix(number_of_channels * number_of_channels, 0.5);
    species.add_kinetic_energy_density_part(d_matrix, context, no_potential, no_potential);
    for (const Real entry : d_matrix) {
        EXPECT_DOUBLE_EQ(entry, 0.5);
    }

    // T_00 that dies off inside the sphere, the same in both branches.
    LmChannels potential = no_potential;
    for (std::size_t point = 0; point < mesh_size; point++) {
        const Real radius = carbon->radial_grid[point];
        potential[0][point] = std::exp(-4.0 * radius * radius);
    }
    std::vector<Real> with_potential(number_of_channels * number_of_channels, 0.0);
    species.add_kinetic_energy_density_part(with_potential, context, potential, no_potential);
    Real largest = 0.0;
    for (std::size_t first = 0; first < number_of_channels; first++) {
        for (std::size_t second = 0; second < number_of_channels; second++) {
            const Real entry = with_potential[first * number_of_channels + second];
            largest = std::max(largest, std::abs(entry));
            EXPECT_NEAR(entry, with_potential[second * number_of_channels + first], 1e-12);
        }
    }
    // ½ ∫ v_τ |∇φ|² of a channel with itself is positive for a positive v_τ.
    EXPECT_GT(with_potential[0], 0.0);
    EXPECT_GT(largest, 0.0);

    // The pseudo branch enters negatively: the same potential in both takes the pseudo part away.
    std::vector<Real> both(number_of_channels * number_of_channels, 0.0);
    species.add_kinetic_energy_density_part(both, context, potential, potential);
    std::vector<Real> pseudo_only(number_of_channels * number_of_channels, 0.0);
    species.add_kinetic_energy_density_part(pseudo_only, context, no_potential, potential);
    for (std::size_t entry = 0; entry < both.size(); entry++) {
        EXPECT_NEAR(both[entry], with_potential[entry] + pseudo_only[entry], 1e-12);
    }
    EXPECT_LT(pseudo_only[0], 0.0);
}
