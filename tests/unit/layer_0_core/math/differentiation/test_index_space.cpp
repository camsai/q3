/**
 * The derivative of a tabulated function taken in index space.
 *
 * Three properties pin the routine: its stencils are exact for a quartic in
 * the index, at the ends as in the interior; on a logarithmic mesh, where the
 * function is smooth in the index and not in the coordinate, its error falls
 * with the fourth power of the spacing; and a mesh too short for its one-sided
 * stencils gives zeros instead of reading past the table.
 */

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/types/init.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace q3;

TEST(DerivativeInIndexSpaceTest, IsExactForAQuarticAtEveryPoint) {
    // A uniform grid of spacing 0.5: the index is the coordinate over 0.5, the measure 0.5.
    const int mesh_size = 12;
    const Real spacing = 0.5;
    std::vector<Real> values(mesh_size);
    std::vector<Real> measures(mesh_size, spacing);
    std::vector<Real> expected(mesh_size);
    for (int index = 0; index < mesh_size; index++) {
        const Real position = spacing * index;
        values[index] =
            0.3 * std::pow(position, 4) - 1.1 * std::pow(position, 3) + 2.0 * position - 0.7;
        expected[index] = 1.2 * std::pow(position, 3) - 3.3 * position * position + 2.0;
    }
    const std::vector<Real> derivative = derivative_in_index_space(values, measures, mesh_size);
    ASSERT_EQ(static_cast<int>(derivative.size()), mesh_size);
    // The interior, the two one-sided points at each end: all fourth order, so all exact.
    for (int index = 0; index < mesh_size; index++)
        EXPECT_NEAR(derivative[index], expected[index], 1e-10) << "point " << index;
}

TEST(DerivativeInIndexSpaceTest, UsesTheCentralStencilInsideAndTheOneSidedOnesAtTheEnds) {
    /**
     * Every stencil is exact for a quartic, so a quartic cannot tell them
     * apart; a quintic can. Its fifth derivative, 120, is constant, so each
     * stencil misses the derivative by the same amount at every point it is
     * used at: by 4 h⁴ for the central one and by 24 h⁴ for the one-sided
     * ones, short both times. Sixteen interior points beside the two at each
     * end.
     */
    const int mesh_size = 20;
    const Real spacing = 0.5;
    std::vector<Real> values(mesh_size);
    std::vector<Real> expected(mesh_size);
    for (int index = 0; index < mesh_size; index++) {
        const Real position = spacing * index - 2.0;
        values[index] = std::pow(position, 5) - 0.6 * position * position + 1.5;
        expected[index] = 5.0 * std::pow(position, 4) - 1.2 * position;
    }
    const std::vector<Real> derivative =
        derivative_in_index_space(values, std::vector<Real>(mesh_size, spacing), mesh_size);
    const Real fourth_power = std::pow(spacing, 4);
    for (int index = 2; index < mesh_size - 2; index++)
        EXPECT_NEAR(derivative[index] - expected[index], -4.0 * fourth_power, 1e-10)
            << "interior point " << index;
    for (int index : {0, 1, mesh_size - 2, mesh_size - 1})
        EXPECT_NEAR(derivative[index] - expected[index], -24.0 * fourth_power, 1e-10)
            << "end point " << index;
}

TEST(DerivativeInIndexSpaceTest, ConvergesWithTheFourthPowerOnALogarithmicMesh) {
    /**
     * r e^{-0.7 r} on r_i = r_0 e^{h i}, whose measure is r_i h: an atom's
     * radial mesh. The worst error over the interior and the worst over the
     * two points at each end are followed apart, at the same radii on both
     * meshes, so that neither can hide behind the other.
     */
    struct Errors {
        Real interior;
        Real ends;
    };
    auto errors_with = [](int mesh_size) {
        const Real first_radius = 1e-4;
        const Real last_radius = 20.0;
        const Real spacing = std::log(last_radius / first_radius) / (mesh_size - 1);
        std::vector<Real> radius(mesh_size);
        std::vector<Real> measures(mesh_size);
        std::vector<Real> values(mesh_size);
        for (int index = 0; index < mesh_size; index++) {
            radius[index] = first_radius * std::exp(spacing * index);
            measures[index] = radius[index] * spacing;
            values[index] = radius[index] * std::exp(-0.7 * radius[index]);
        }
        const std::vector<Real> derivative = derivative_in_index_space(values, measures, mesh_size);
        Errors errors{0.0, 0.0};
        for (int index = 0; index < mesh_size; index++) {
            const Real expected = std::exp(-0.7 * radius[index]) * (1.0 - 0.7 * radius[index]);
            const Real error = std::abs(derivative[index] - expected);
            const bool at_an_end = index < 2 || index >= mesh_size - 2;
            Real& worst = at_an_end ? errors.ends : errors.interior;
            worst = std::max(worst, error);
        }
        return errors;
    };
    const Errors coarse = errors_with(401);
    const Errors fine = errors_with(801);
    EXPECT_LT(coarse.interior, 1e-5);
    // Halving the spacing divides a fourth-order error by sixteen, a third-order one by eight.
    EXPECT_GT(coarse.interior / fine.interior, 12.0)
        << "coarse " << coarse.interior << ", fine " << fine.interior;
    EXPECT_GT(coarse.ends / fine.ends, 12.0) << "coarse " << coarse.ends << ", fine " << fine.ends;
}

TEST(DerivativeInIndexSpaceTest, MeshTooShortForItsStencilsGivesZeros) {
    // The second point's one-sided stencil reaches four points ahead: six points at least.
    for (int mesh_size = 0; mesh_size < 6; mesh_size++) {
        std::vector<Real> values(mesh_size);
        for (int index = 0; index < mesh_size; index++)
            values[index] = 1.0 + index * index;
        const std::vector<Real> measures(mesh_size, 1.0);
        const std::vector<Real> derivative = derivative_in_index_space(values, measures, mesh_size);
        ASSERT_EQ(static_cast<int>(derivative.size()), mesh_size);
        for (Real value : derivative)
            EXPECT_EQ(value, 0.0) << "mesh of " << mesh_size;
    }
    // Six points are enough, and a quadratic is then exact.
    std::vector<Real> values(6);
    for (int index = 0; index < 6; index++)
        values[index] = 1.0 + index * index;
    const std::vector<Real> derivative =
        derivative_in_index_space(values, std::vector<Real>(6, 1.0), 6);
    for (int index = 0; index < 6; index++)
        EXPECT_NEAR(derivative[index], 2.0 * index, 1e-12) << "point " << index;
}
