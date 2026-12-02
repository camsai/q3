#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/flavors/non_self_consistent_field.hpp"

using namespace q3;

/**
 * The working basis a non-self-consistent pass runs with: a default below the
 * floor is raised, and a factor the deck named is kept, even below it.
 */
TEST(NonSelfConsistentFieldDavidsonBasis, TheDefaultIsRaisedToTheFloor) {
    const int floor = constants::non_self_consistent_field_minimum_davidson_basis_expansion_factor;
    EXPECT_EQ(non_self_consistent_field_davidson_basis_expansion_factor(2, false), floor);
}

TEST(NonSelfConsistentFieldDavidsonBasis, AFactorTheDeckNamedIsKeptEvenBelowTheFloor) {
    EXPECT_EQ(non_self_consistent_field_davidson_basis_expansion_factor(2, true), 2);
}

TEST(NonSelfConsistentFieldDavidsonBasis, ALargerFactorIsNeverLowered) {
    EXPECT_EQ(non_self_consistent_field_davidson_basis_expansion_factor(6, false), 6);
    EXPECT_EQ(non_self_consistent_field_davidson_basis_expansion_factor(6, true), 6);
}

/**
 * The k-point set a non-self-consistent pass accepts: an explicit list, or a
 * grid the input stated, reduced by symmetry unless disable_symmetry is set --
 * and never a reduced grid for a consumer that needs the full one.
 */
namespace {

InputData make_grid_input(int dimension) {
    InputData input;
    input.kpoint_grid_dimension_1 = dimension;
    input.kpoint_grid_dimension_2 = dimension;
    input.kpoint_grid_dimension_3 = dimension;
    input.kpoint_grid_set_by_input = true;
    return input;
}

void expect_refusal_naming(const InputData& input, const std::string& expected_text) {
    try {
        validate_non_self_consistent_field_kpoints(input);
        FAIL() << "expected a refusal naming '" << expected_text << "'";
    } catch (const std::runtime_error& refusal) {
        EXPECT_NE(std::string(refusal.what()).find(expected_text), std::string::npos)
            << refusal.what();
    }
}

} // namespace

TEST(NonSelfConsistentFieldKpoints, AnExplicitListIsAlwaysAccepted) {
    InputData input;
    input.kpoints_list = {{Vector3D{0.0, 0.0, 0.0}, 1.0}};
    input.compute_projections = true;
    EXPECT_NO_THROW(validate_non_self_consistent_field_kpoints(input));
}

TEST(NonSelfConsistentFieldKpoints, AStatedGridIsAccepted) {
    EXPECT_NO_THROW(validate_non_self_consistent_field_kpoints(make_grid_input(8)));
}

TEST(NonSelfConsistentFieldKpoints, TheDefaultGridIsNotTakenForOneTheInputAskedFor) {
    InputData input;
    expect_refusal_naming(input, "kpoints_list");
}

TEST(NonSelfConsistentFieldKpoints, ProjectionsOnAReducedGridAreRefused) {
    InputData input = make_grid_input(8);
    input.compute_projections = true;
    expect_refusal_naming(input, "disable_symmetry");
}

TEST(NonSelfConsistentFieldKpoints, InterpolationOnAReducedGridIsRefused) {
    InputData input = make_grid_input(4);
    input.interpolation.method = "wannier";
    expect_refusal_naming(input, "disable_symmetry");
}

TEST(NonSelfConsistentFieldKpoints, DisablingSymmetryKeepsTheFullGridForProjections) {
    InputData input = make_grid_input(8);
    input.compute_projections = true;
    input.disable_symmetry = true;
    EXPECT_NO_THROW(validate_non_self_consistent_field_kpoints(input));
}
