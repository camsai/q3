/**
 * The pair functions p^L_ab(r) = s_a s_b + A^L_ab u_a u_b / r² of a dataset's
 * partial waves, against their definition.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/math/differentiation/radial_function_slope.hpp"
#include "layer_4_computation/kinetic_energy_density/one_center/internal/pair_functions.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "utils/paw_dataset.hpp"

using namespace q3;
using namespace q3::paw_one_center;

TEST(OneCenterKineticEnergyDensityPairFunctions, CoverTheDatasetsMeshAndTheDensitysHarmonics) {
    const auto carbon = test_support::load_paw_dataset("C");
    const OneCenterKineticEnergyDensityPairFunctions pair_functions(*carbon);
    EXPECT_EQ(pair_functions.mesh_size(), carbon->mesh_size);
    EXPECT_EQ(pair_functions.number_of_lm(), density_lm_count(*carbon));
    EXPECT_EQ(pair_functions.all_electron(0, 0, 0).size(),
              static_cast<std::size_t>(carbon->mesh_size));
}

TEST(OneCenterKineticEnergyDensityPairFunctions, AreTheSlopeProductPlusTheTangentialTerm) {
    const auto carbon = test_support::load_paw_dataset("C");
    const OneCenterKineticEnergyDensityPairFunctions pair_functions(*carbon);
    const int number_of_degrees = 2 * maximum_partial_wave_angular_momentum(*carbon) + 1;

    for (int first = 0; first < carbon->number_of_projectors; first++) {
        for (int second = 0; second < carbon->number_of_projectors; second++) {
            const auto& wave_first = carbon->partial_waves_pseudo[first];
            const auto& wave_second = carbon->partial_waves_pseudo[second];
            const std::vector<Real> slope_first =
                radial_function_slope(wave_first.radial_values,
                                      carbon->radial_grid,
                                      carbon->radial_grid_derivative,
                                      carbon->mesh_size);
            const std::vector<Real> slope_second =
                radial_function_slope(wave_second.radial_values,
                                      carbon->radial_grid,
                                      carbon->radial_grid_derivative,
                                      carbon->mesh_size);
            const Real eigenvalue_sum = static_cast<Real>(
                wave_first.angular_momentum * (wave_first.angular_momentum + 1) +
                wave_second.angular_momentum * (wave_second.angular_momentum + 1));
            for (int degree = 0; degree < number_of_degrees; degree++) {
                const Real tangential = 0.5 * (eigenvalue_sum - degree * (degree + 1));
                const std::vector<Real>& pseudo = pair_functions.pseudo(first, second, degree);
                for (int point = 0; point < carbon->mesh_size; point += 37) {
                    const Real radius = carbon->radial_grid[point];
                    const Real expected = slope_first[point] * slope_second[point] +
                                          tangential * wave_first.radial_values[point] *
                                              wave_second.radial_values[point] / (radius * radius);
                    EXPECT_NEAR(pseudo[point], expected, 1e-12 * (1.0 + std::abs(expected)))
                        << first << " " << second << " L = " << degree << " point " << point;
                }
            }
        }
    }
}

TEST(OneCenterKineticEnergyDensityPairFunctions, AreSymmetricInTheTwoChannels) {
    const auto carbon = test_support::load_paw_dataset("C");
    const OneCenterKineticEnergyDensityPairFunctions pair_functions(*carbon);
    const int number_of_degrees = 2 * maximum_partial_wave_angular_momentum(*carbon) + 1;
    for (int first = 0; first < carbon->number_of_projectors; first++) {
        for (int second = 0; second < first; second++) {
            for (int degree = 0; degree < number_of_degrees; degree++) {
                // To rounding: the two orders multiply the same three factors differently.
                for (int point = 0; point < carbon->mesh_size; point += 29) {
                    const Real all_electron =
                        pair_functions.all_electron(first, second, degree)[point];
                    const Real pseudo = pair_functions.pseudo(first, second, degree)[point];
                    EXPECT_NEAR(all_electron,
                                pair_functions.all_electron(second, first, degree)[point],
                                1e-13 * (1.0 + std::abs(all_electron)));
                    EXPECT_NEAR(pseudo,
                                pair_functions.pseudo(second, first, degree)[point],
                                1e-13 * (1.0 + std::abs(pseudo)));
                }
            }
        }
    }
}

TEST(OneCenterKineticEnergyDensityPairFunctions, AllElectronAndPseudoMeetBeyondTheSphere) {
    // The partial waves are the same function outside the augmentation sphere, so their τ is.
    const auto carbon = test_support::load_paw_dataset("C");
    const OneCenterKineticEnergyDensityPairFunctions pair_functions(*carbon);
    const int beyond_sphere = carbon->augmentation_cutoff_radius_index + 40;
    ASSERT_LT(beyond_sphere, carbon->mesh_size - 2);
    const Real all_electron = pair_functions.all_electron(0, 0, 0)[beyond_sphere];
    const Real pseudo = pair_functions.pseudo(0, 0, 0)[beyond_sphere];
    EXPECT_NEAR(all_electron, pseudo, 1e-6 * (std::abs(all_electron) + 1e-12));
}
