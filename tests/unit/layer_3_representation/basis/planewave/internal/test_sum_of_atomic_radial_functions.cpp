/**
 * sum_of_atomic_radial_functions(): every coefficient is its atoms' phases
 * times their species' transform over the cell volume, a species whose
 * transform is zero adds nothing, and a Γ-only basis gives the full sphere's
 * coefficients on the half it keeps.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <map>
#include <tuple>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/basis/planewave/internal/sum_of_atomic_radial_functions.hpp"
#include "utils/two_species_projector_system.hpp"

using namespace q3;
using test_support::TwoSpeciesProjectorSystem;

namespace {

/// A smooth transform that differs between the two species.
Real species_transform(int species_index, Real q_value) {
    return (1.0 + species_index) * std::exp(-q_value * q_value / 7.0);
}

/// Σ_a f_{s(a)}(|G|) e^{−iG·R_a} / Ω at one G-vector, from the definition, over the atoms kept.
Complex expected_coefficient(const TwoSpeciesProjectorSystem& system,
                             const PlanewaveBasis& basis,
                             int g_vector_index,
                             int kept_species) {
    Complex sum(0.0, 0.0);
    const auto& g_vector = basis.g_vectors()[g_vector_index];
    const Real q_value = basis.g_vector_magnitudes()[g_vector_index];
    for (int atom_index = 0; atom_index < system.crystal_structure.number_of_atoms();
         atom_index++) {
        const int species_index = system.crystal_structure.species_type_index(atom_index);
        if (kept_species >= 0 && species_index != kept_species)
            continue;
        const Real angle =
            constants::two_pi *
            g_vector.g_cart.dot(
                system.crystal_structure.convert_from_crystal_to_cartesian(atom_index));
        sum +=
            species_transform(species_index, q_value) * Complex(std::cos(angle), -std::sin(angle));
    }
    return sum / system.crystal_structure.cell_volume();
}

} // namespace

TEST(SumOfAtomicRadialFunctions, EachCoefficientIsItsAtomsPhasesTimesTheirTransform) {
    const TwoSpeciesProjectorSystem system;
    const std::vector<Complex> sum = sum_of_atomic_radial_functions(
        system.crystal_structure, system.planewave_basis, 2, species_transform);
    ASSERT_EQ(static_cast<int>(sum.size()), system.planewave_basis.number_of_g_vectors());
    for (int g_vector_index = 0; g_vector_index < system.planewave_basis.number_of_g_vectors();
         g_vector_index++) {
        const Complex expected =
            expected_coefficient(system, system.planewave_basis, g_vector_index, -1);
        ASSERT_NEAR(sum[g_vector_index].real(), expected.real(), 1e-14) << "G " << g_vector_index;
        ASSERT_NEAR(sum[g_vector_index].imag(), expected.imag(), 1e-14) << "G " << g_vector_index;
    }
}

TEST(SumOfAtomicRadialFunctions, AtGammaItIsTheTransformsAtZeroOverTheVolume) {
    const TwoSpeciesProjectorSystem system;
    ASSERT_EQ(system.planewave_basis.first_nonzero_g_index(), 1);
    const std::vector<Complex> sum = sum_of_atomic_radial_functions(
        system.crystal_structure, system.planewave_basis, 2, species_transform);
    // Two atoms of each species.
    const Real expected = 2.0 * (species_transform(0, 0.0) + species_transform(1, 0.0)) /
                          system.crystal_structure.cell_volume();
    EXPECT_NEAR(sum[0].real(), expected, 1e-15 * expected);
    EXPECT_EQ(sum[0].imag(), 0.0);
}

TEST(SumOfAtomicRadialFunctions, SpeciesWhoseTransformIsZeroAddsNothing) {
    const TwoSpeciesProjectorSystem system;
    const std::vector<Complex> sum = sum_of_atomic_radial_functions(
        system.crystal_structure, system.planewave_basis, 2, [](int species_index, Real q_value) {
            return species_index == 0 ? species_transform(0, q_value) : 0.0;
        });
    for (int g_vector_index = 0; g_vector_index < system.planewave_basis.number_of_g_vectors();
         g_vector_index++) {
        const Complex expected =
            expected_coefficient(system, system.planewave_basis, g_vector_index, 0);
        ASSERT_NEAR(sum[g_vector_index].real(), expected.real(), 1e-14) << "G " << g_vector_index;
        ASSERT_NEAR(sum[g_vector_index].imag(), expected.imag(), 1e-14) << "G " << g_vector_index;
    }
}

TEST(SumOfAtomicRadialFunctions, GammaOnlyBasisGivesTheFullSpheresCoefficientsOnItsHalf) {
    TwoSpeciesProjectorSystem system;
    PlanewaveBasis half_sphere;
    half_sphere.generate(
        system.serial_policy, system.crystal_structure, 6.0, 24.0, /*is_gamma_only=*/true);
    ASSERT_TRUE(half_sphere.is_gamma_only());
    ASSERT_LT(half_sphere.number_of_g_vectors(), system.planewave_basis.number_of_g_vectors());
    const std::vector<Complex> full = sum_of_atomic_radial_functions(
        system.crystal_structure, system.planewave_basis, 2, species_transform);
    const std::vector<Complex> half =
        sum_of_atomic_radial_functions(system.crystal_structure, half_sphere, 2, species_transform);

    std::map<std::tuple<int, int, int>, int> full_index_of;
    for (int g_vector_index = 0; g_vector_index < system.planewave_basis.number_of_g_vectors();
         g_vector_index++) {
        const auto& miller = system.planewave_basis.g_vectors()[g_vector_index].miller;
        full_index_of[{miller[0], miller[1], miller[2]}] = g_vector_index;
    }
    for (int g_vector_index = 0; g_vector_index < half_sphere.number_of_g_vectors();
         g_vector_index++) {
        const auto& miller = half_sphere.g_vectors()[g_vector_index].miller;
        const auto found = full_index_of.find({miller[0], miller[1], miller[2]});
        ASSERT_NE(found, full_index_of.end()) << "G " << g_vector_index;
        EXPECT_NEAR(half[g_vector_index].real(), full[found->second].real(), 1e-15)
            << "G " << g_vector_index;
        EXPECT_NEAR(half[g_vector_index].imag(), full[found->second].imag(), 1e-15)
            << "G " << g_vector_index;
    }
}
