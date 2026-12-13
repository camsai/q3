/**
 * fit_least_squares_parabola(): it recovers a parabola through points that
 * lie on one, gives the least-squares fit, which a noise symmetric about a
 * parabola leaves at that parabola, and refuses what does not determine one.
 */

#include "layer_0_core/math/least_squares_parabola.hpp"
#include "layer_0_core/types/init.hpp"
#include <gtest/gtest.h>

#include <array>
#include <stdexcept>
#include <vector>

using namespace q3;

TEST(LeastSquaresParabolaTest, RecoversAParabolaThroughPointsOnIt) {
    // Unevenly spaced abscissae in [-1, 1], as a window of a logarithmic mesh gives.
    const std::vector<Real> abscissae = {-1.0, -0.71, -0.4, -0.12, 0.05, 0.3, 0.62, 1.0};
    std::vector<Real> ordinates;
    for (Real abscissa : abscissae)
        ordinates.push_back(0.37 - 1.9 * abscissa + 0.82 * abscissa * abscissa);
    const std::array<Real, 3> coefficients = fit_least_squares_parabola(abscissae, ordinates);
    EXPECT_NEAR(coefficients[0], 0.37, 1e-13);
    EXPECT_NEAR(coefficients[1], -1.9, 1e-13);
    EXPECT_NEAR(coefficients[2], 0.82, 1e-13);
}

TEST(LeastSquaresParabolaTest, ThreePointsGiveTheParabolaThroughThem) {
    const std::array<Real, 3> coefficients =
        fit_least_squares_parabola({-1.0, 0.0, 1.0}, {3.0, 1.0, 1.0});
    // y = 1 − z + z²: through (−1, 3), (0, 1) and (1, 1).
    EXPECT_NEAR(coefficients[0], 1.0, 1e-14);
    EXPECT_NEAR(coefficients[1], -1.0, 1e-14);
    EXPECT_NEAR(coefficients[2], 1.0, 1e-14);
}

TEST(LeastSquaresParabolaTest, NoiseOddAboutTheCentreLeavesTheCurvature) {
    /**
     * A cubic term on symmetric abscissae is orthogonal to 1 and z², so the
     * fit keeps the constant and the curvature and moves only the slope, by
     * the projection of z³ on z: Σz⁴/Σz² times its coefficient.
     */
    const std::vector<Real> abscissae = {-1.0, -0.5, 0.0, 0.5, 1.0};
    std::vector<Real> ordinates;
    for (Real abscissa : abscissae)
        ordinates.push_back(2.0 + 0.5 * abscissa - 3.0 * abscissa * abscissa +
                            1e-3 * abscissa * abscissa * abscissa);
    const std::array<Real, 3> coefficients = fit_least_squares_parabola(abscissae, ordinates);
    const Real sum_of_squares = 2.0 * (1.0 + 0.25);
    const Real sum_of_fourth_powers = 2.0 * (1.0 + 0.0625);
    EXPECT_NEAR(coefficients[0], 2.0, 1e-14);
    EXPECT_NEAR(coefficients[1], 0.5 + 1e-3 * sum_of_fourth_powers / sum_of_squares, 1e-14);
    EXPECT_NEAR(coefficients[2], -3.0, 1e-14);
}

TEST(LeastSquaresParabolaTest, FewerThanThreePointsOrUnpairedValuesAreRefused) {
    EXPECT_THROW((void)fit_least_squares_parabola({0.0, 1.0}, {1.0, 2.0}), std::invalid_argument);
    EXPECT_THROW((void)fit_least_squares_parabola({0.0, 1.0, 2.0}, {1.0, 2.0}),
                 std::invalid_argument);
}

TEST(LeastSquaresParabolaTest, FewerThanThreeDistinctAbscissaeAreRefused) {
    // Five points on two abscissae, and on one: no parabola is determined, however many points.
    EXPECT_THROW(
        (void)fit_least_squares_parabola({0.5, 0.5, -0.25, 0.5, -0.25}, {1.0, 1.1, 0.3, 0.9, 0.2}),
        std::invalid_argument);
    EXPECT_THROW((void)fit_least_squares_parabola({0.5, 0.5, 0.5}, {1.0, 2.0, 3.0}),
                 std::invalid_argument);
}
