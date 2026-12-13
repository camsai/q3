/**
 * The one-center valence kinetic energy density against two identities that
 * share none of its code.
 *
 * 1. One orbital. For occupancies ρ_ij = c_i c_j the sphere holds a single
 *    real orbital ψ = Σ c_i φ_i, whose τ = ½|∇ψ|² is the least its density
 *    n = ψ² allows, |∇n|²/(8n), at every point. The left side comes from
 *    OneCenterValenceKineticEnergyDensities, through the Gaunt series and the
 *    Laplacian-of-a-product formula; the right side from the density channels
 *    and the gradient the GGA terms use, whose angular derivatives are taken
 *    numerically on the sphere. A wrong factor, sign or angular coefficient
 *    in either breaks it pointwise.
 *
 * 2. Kinetic energy. ∫(τ¹ − τ̃¹) d³r is Σ ρ_ij (T_ij − T̃_ij) with
 *    T_ij = ⟨φ_i|−½∇²|φ_j⟩: the two forms of the kinetic energy differ by a
 *    surface term, which cancels between the all-electron and pseudo partial
 *    waves because they are equal beyond the augmentation radius. The right
 *    side takes second derivatives of the partial waves; the left takes first
 *    derivatives and squares them.
 *
 * Random occupancies and coefficients are used on purpose: an identity can hold
 * for a diagonal, physically plausible case and fail for the cross terms a real
 * SCF produces. The tolerances were established on these datasets.
 */

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/math/integration/simpson.hpp"
#include "layer_0_core/math/spherical/coefficients.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/kinetic_energy_density/one_center/internal/pair_functions.hpp"
#include "layer_4_computation/kinetic_energy_density/one_center/valence.hpp"
#include "layer_4_computation/paw/one_center/angular_grid.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"
#include "layer_4_computation/paw/one_center/gradient.hpp"
#include "utils/one_center_occupancies.hpp"
#include "utils/paw_dataset.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q3;
using namespace q3::paw_one_center;
using q3::test_support::random_occupancies;

namespace {

/// The tables the one-center routines share for one dataset.
struct Fixture {
    std::unique_ptr<PawPseudopotential> paw;
    ChannelExpansion expansion;
    GauntCoefficientTable gaunt;
    std::vector<AngularPoint> angular_grid;
    std::vector<std::vector<Real>> harmonics;
    std::vector<std::vector<std::array<Real, 3>>> harmonic_gradients;
    OneCenterKineticEnergyDensityPairFunctions pair_functions;

    explicit Fixture(std::unique_ptr<PawPseudopotential> dataset)
        : paw(std::move(dataset)), pair_functions(*paw) {
        expansion = expand_channels(*paw);
        const int maximum = maximum_partial_wave_angular_momentum(*paw);
        gaunt = generate_gaunt_coefficients(maximum);
        angular_grid = build_angular_grid(2 * maximum + 1);
        harmonics = tabulate_harmonics(angular_grid, density_lm_count(*paw));
        harmonic_gradients = tabulate_harmonic_gradients(angular_grid, density_lm_count(*paw));
    }
};

/// ρ_ij = c_i c_j for random c: the occupancies of one real orbital.
OnSiteOccupancies single_orbital_occupancies(int number_of_channels, unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<Real> distribution(-1.0, 1.0);
    std::vector<Real> coefficients(static_cast<size_t>(number_of_channels));
    for (Real& coefficient : coefficients)
        coefficient = distribution(generator);
    auto occupancies = OnSiteOccupancies::zeros(number_of_channels);
    for (int first = 0; first < number_of_channels; first++)
        for (int second = 0; second < number_of_channels; second++)
            occupancies.at(0, first, second) = coefficients[first] * coefficients[second];
    return occupancies;
}

/**
 * The largest relative difference, over every radius inside the augmentation
 * sphere and every direction of the angular grid, between τ¹ from
 * `kinetic_channels` and |∇n|²/(8n) from `density_channels` (both r-weighted).
 * Directions where the orbital has a node, and n is a small fraction of its
 * largest value on that shell, are left out: the right side is 0/0 there.
 */
Real worst_departure_from_single_orbital_value(
    const Fixture& fixture,
    const std::vector<std::vector<Real>>& kinetic_channels,
    const std::vector<std::vector<Real>>& density_channels) {
    const PawPseudopotential& paw = *fixture.paw;
    const int number_of_lm = static_cast<int>(density_channels.size());
    const int number_of_angles = static_cast<int>(fixture.angular_grid.size());

    std::vector<std::vector<Real>> values(number_of_lm, std::vector<Real>(paw.mesh_size, 0.0));
    std::vector<std::vector<Real>> derivatives(number_of_lm);
    for (int lm = 0; lm < number_of_lm; lm++) {
        for (int point = 0; point < paw.mesh_size; point++)
            values[lm][point] =
                density_channels[lm][point] / (paw.radial_grid[point] * paw.radial_grid[point]);
        derivatives[lm] =
            derivative_in_index_space(values[lm], paw.radial_grid_derivative, paw.mesh_size);
    }

    Real worst = 0.0;
    int compared = 0;
    std::vector<Real> values_at_radius(number_of_lm), derivatives_at_radius(number_of_lm);
    for (int point = 0; point < paw.augmentation_cutoff_radius_index; point++) {
        const Real radius = paw.radial_grid[point];
        for (int lm = 0; lm < number_of_lm; lm++) {
            values_at_radius[lm] = values[lm][point];
            derivatives_at_radius[lm] = derivatives[lm][point];
        }
        const GradientAtRadius gradient = build_gradient_at_radius(values_at_radius,
                                                                   derivatives_at_radius,
                                                                   radius,
                                                                   fixture.harmonics,
                                                                   fixture.harmonic_gradients);
        std::vector<Real> density(number_of_angles, 0.0);
        std::vector<Real> kinetic(number_of_angles, 0.0);
        for (int angle = 0; angle < number_of_angles; angle++) {
            for (int lm = 0; lm < number_of_lm; lm++) {
                density[angle] += values_at_radius[lm] * fixture.harmonics[angle][lm];
                kinetic[angle] += kinetic_channels[lm][point] * fixture.harmonics[angle][lm];
            }
            kinetic[angle] /= radius * radius;
        }
        const Real largest_density = *std::max_element(density.begin(), density.end());
        for (int angle = 0; angle < number_of_angles; angle++) {
            if (density[angle] < 1e-2 * largest_density)
                continue;
            const Real least = gradient.gradient_squared[angle] / (8.0 * density[angle]);
            worst = std::max(worst, std::abs(kinetic[angle] - least) / kinetic[angle]);
            compared++;
        }
    }
    EXPECT_GT(compared, 500) << "too few points compared for the identity to mean anything";
    return worst;
}

/// T_ij − T̃_ij for two radial channels of equal l, integrated over the first `points` points.
Real kinetic_energy_difference(const PawPseudopotential& paw, int first, int second, int points) {
    const int angular_momentum = paw.partial_waves_all_electron[first].angular_momentum;
    const Real centrifugal = static_cast<Real>(angular_momentum * (angular_momentum + 1));
    auto integrand_of = [&](const std::vector<Real>& bra, const std::vector<Real>& ket) {
        const std::vector<Real> slope =
            derivative_in_index_space(ket, paw.radial_grid_derivative, paw.mesh_size);
        const std::vector<Real> curvature =
            derivative_in_index_space(slope, paw.radial_grid_derivative, paw.mesh_size);
        std::vector<Real> integrand(static_cast<size_t>(paw.mesh_size));
        for (int point = 0; point < paw.mesh_size; point++) {
            const Real radius = paw.radial_grid[point];
            integrand[point] = 0.5 * bra[point] *
                               (-curvature[point] + centrifugal * ket[point] / (radius * radius));
        }
        return integrand;
    };
    std::vector<Real> all_electron =
        integrand_of(paw.partial_waves_all_electron[first].radial_values,
                     paw.partial_waves_all_electron[second].radial_values);
    const std::vector<Real> pseudo = integrand_of(paw.partial_waves_pseudo[first].radial_values,
                                                  paw.partial_waves_pseudo[second].radial_values);
    for (int point = 0; point < paw.mesh_size; point++)
        all_electron[point] -= pseudo[point];
    return simpson_rule(all_electron, paw.radial_grid_derivative, points);
}

} // namespace

TEST(OneCenterValenceKineticEnergyDensitiesTest, HasTheChannelsOfTheDensity) {
    Fixture fixture(test_support::load_paw_dataset("Cu"));
    auto occupancies = random_occupancies(fixture.expansion.size(), 11);
    OneCenterValenceKineticEnergyDensities kinetic(
        fixture.pair_functions, fixture.expansion, occupancies, fixture.gaunt, 0);
    EXPECT_EQ(kinetic.number_of_lm(), density_lm_count(*fixture.paw));
    EXPECT_EQ(kinetic.mesh_size(), fixture.paw->mesh_size);
    ASSERT_EQ(static_cast<int>(kinetic.all_electron().size()), kinetic.number_of_lm());
    ASSERT_EQ(static_cast<int>(kinetic.pseudo().size()), kinetic.number_of_lm());
}

TEST(OneCenterValenceKineticEnergyDensitiesTest,
     OneOrbitalHasTheLeastItsDensityAllowsAtEveryPoint) {
    for (const auto& element : {"C", "Si", "Cu"}) {
        Fixture fixture(test_support::load_paw_dataset(element));
        for (unsigned seed : {3u, 17u}) {
            auto occupancies = single_orbital_occupancies(fixture.expansion.size(), seed);
            OneCenterValenceKineticEnergyDensities kinetic(
                fixture.pair_functions, fixture.expansion, occupancies, fixture.gaunt, 0);
            auto densities = build_one_center_densities(
                *fixture.paw, fixture.expansion, occupancies, fixture.gaunt, 0);
            /**
             * Measured: 2.2e-5 at the worst point of the six cases (silicon,
             * seed 17), the nucleus included, where both sides tend to the same
             * value that is not zero for an orbital with an s component. A
             * wrong factor or angular coefficient gives an error of order one.
             */
            EXPECT_LT(worst_departure_from_single_orbital_value(
                          fixture, kinetic.all_electron(), densities.all_electron),
                      5e-5)
                << element << " seed " << seed;
        }
    }
}

TEST(OneCenterValenceKineticEnergyDensitiesTest, PseudoSideSatisfiesTheSameIdentity) {
    /**
     * The pseudo density the engine builds carries the compensation charge,
     * which has no τ, so the identity is stated for the bare φ̃_i φ̃_j density:
     * a copy of the dataset with the pseudo partial waves in the all-electron
     * slot has exactly that as its all-electron density, and its all-electron
     * τ must be the original's pseudo τ.
     */
    for (const auto& element : {"Si", "Cu"}) {
        Fixture original(test_support::load_paw_dataset(element));
        auto swapped_dataset = test_support::load_paw_dataset(element);
        swapped_dataset->partial_waves_all_electron = swapped_dataset->partial_waves_pseudo;
        Fixture swapped(std::move(swapped_dataset));

        auto occupancies = single_orbital_occupancies(original.expansion.size(), 5);
        OneCenterValenceKineticEnergyDensities kinetic(
            original.pair_functions, original.expansion, occupancies, original.gaunt, 0);
        OneCenterValenceKineticEnergyDensities swapped_kinetic(
            swapped.pair_functions, swapped.expansion, occupancies, swapped.gaunt, 0);
        for (int lm = 0; lm < kinetic.number_of_lm(); lm++) {
            for (int point = 0; point < kinetic.mesh_size(); point++) {
                const Real expected = swapped_kinetic.all_electron()[lm][point];
                ASSERT_NEAR(
                    kinetic.pseudo()[lm][point], expected, 1e-13 * (1.0 + std::abs(expected)))
                    << element << " lm " << lm << " point " << point;
            }
        }

        auto densities = build_one_center_densities(
            *swapped.paw, swapped.expansion, occupancies, swapped.gaunt, 0);
        EXPECT_LT(worst_departure_from_single_orbital_value(
                      swapped, kinetic.pseudo(), densities.all_electron),
                  1e-5)
            << element;
    }
}

TEST(OneCenterValenceKineticEnergyDensitiesTest, IntegratesToTheKineticEnergyOfThePartialWaves) {
    for (const auto& element : {"C", "Si", "Cu"}) {
        Fixture fixture(test_support::load_paw_dataset(element));
        const PawPseudopotential& paw = *fixture.paw;
        // Past the augmentation radius the two sides are equal, so the difference has ended.
        const int points = std::min(paw.mesh_size, paw.augmentation_cutoff_radius_index + 40);
        auto occupancies = random_occupancies(fixture.expansion.size(), 29);
        OneCenterValenceKineticEnergyDensities kinetic(
            fixture.pair_functions, fixture.expansion, occupancies, fixture.gaunt, 0);

        std::vector<Real> spherical_difference(static_cast<size_t>(paw.mesh_size));
        for (int point = 0; point < paw.mesh_size; point++)
            spherical_difference[point] =
                kinetic.all_electron()[0][point] - kinetic.pseudo()[0][point];
        // ∫ τ d³r = √(4π) ∫ r² τ_00 dr, and the channels are stored as r² τ_LM.
        const Real from_density =
            std::sqrt(constants::four_pi) *
            simpson_rule(spherical_difference, paw.radial_grid_derivative, points);

        Real from_partial_waves = 0.0;
        Real scale = 0.0;
        for (int first = 0; first < fixture.expansion.size(); first++) {
            for (int second = 0; second < fixture.expansion.size(); second++) {
                if (fixture.expansion.lm_index[first] != fixture.expansion.lm_index[second])
                    continue;
                const Real term =
                    occupancies.at(0, first, second) *
                    kinetic_energy_difference(paw,
                                              fixture.expansion.radial_channel[first],
                                              fixture.expansion.radial_channel[second],
                                              points);
                from_partial_waves += term;
                scale += std::abs(term);
            }
        }
        /**
         * Measured: 1.9e-6, 5.8e-6 and 1.8e-6 of the scale for C, Si and Cu. The
         * right side differentiates the partial waves twice, across the radius
         * where the pseudo ones were matched; the left side only once.
         */
        EXPECT_NEAR(from_density, from_partial_waves, 2e-5 * scale) << element;
    }
}

TEST(OneCenterValenceKineticEnergyDensitiesTest,
     AllElectronAndPseudoAgreeBeyondTheAugmentationRadius) {
    for (const auto& element : {"C", "Si", "Cu"}) {
        Fixture fixture(test_support::load_paw_dataset(element));
        const PawPseudopotential& paw = *fixture.paw;
        auto occupancies = random_occupancies(fixture.expansion.size(), 41);
        OneCenterValenceKineticEnergyDensities kinetic(
            fixture.pair_functions, fixture.expansion, occupancies, fixture.gaunt, 0);
        Real largest = 0.0;
        for (int point = 0; point < paw.augmentation_cutoff_radius_index; point++)
            largest = std::max(largest, std::abs(kinetic.all_electron()[0][point]));
        for (int lm = 0; lm < kinetic.number_of_lm(); lm++) {
            for (int point = paw.augmentation_cutoff_radius_index + 5;
                 point < paw.augmentation_cutoff_radius_index + 60 && point < paw.mesh_size;
                 point++) {
                EXPECT_NEAR(
                    kinetic.all_electron()[lm][point], kinetic.pseudo()[lm][point], 1e-6 * largest)
                    << element << " lm " << lm << " point " << point;
            }
        }
    }
}
