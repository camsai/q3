#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/grid.hpp"

using namespace q3;

namespace {

/// A skewed cell: a2 leans over a1, so the height along a1 is less than |a1|.
ExchangeCorrelationEvaluationGrid skewed_grid() {
    return ExchangeCorrelationEvaluationGrid(
        {2, 3, 4}, Matrix3x3({4.0, 0.0, 0.0}, {1.0, 3.0, 0.0}, {0.0, 0.0, 2.0}));
}

} // namespace

/// Every point carries the cell's volume divided by the number of points.
TEST(ExchangeCorrelationEvaluationGrid, PointsShareTheCellVolumeEvenly) {
    const ExchangeCorrelationEvaluationGrid grid = skewed_grid();
    EXPECT_EQ(grid.number_of_points(), 24u);
    EXPECT_DOUBLE_EQ(grid.point_volume(), 1.0);
}

/**
 * Point (i1, i2, i3) sits at (i1/d1)·a1 + (i2/d2)·a2 + (i3/d3)·a3 and is
 * stored at i1·d2·d3 + i2·d3 + i3.
 */
TEST(ExchangeCorrelationEvaluationGrid, PointPositionsAreInStorageOrder) {
    const ExchangeCorrelationEvaluationGrid grid = skewed_grid();
    const std::vector<Vector3D> positions = grid.point_positions();
    ASSERT_EQ(positions.size(), grid.number_of_points());
    for (int index_1 = 0; index_1 < 2; ++index_1) {
        for (int index_2 = 0; index_2 < 3; ++index_2) {
            for (int index_3 = 0; index_3 < 4; ++index_3) {
                const Vector3D expected{4.0 * index_1 / 2.0 + 1.0 * index_2 / 3.0,
                                        3.0 * index_2 / 3.0,
                                        2.0 * index_3 / 4.0};
                const Vector3D& position = positions[(index_1 * 3 + index_2) * 4 + index_3];
                for (int axis = 0; axis < 3; ++axis) {
                    EXPECT_NEAR(position[axis], expected[axis], 1e-14)
                        << "point (" << index_1 << ", " << index_2 << ", " << index_3 << ")";
                }
            }
        }
    }
}

/**
 * The height along a lattice vector is the distance between the faces it
 * crosses. In the skewed cell, a1 crosses faces spanned by a2 and a3: the
 * volume 24 over |a2 × a3| = |(6, −2, 0)|. The other two are the plain edge
 * lengths, since a3 is perpendicular to both others and a2's faces are planes
 * of constant y. An FCC cell is three times a/√3, the {111} plane spacing.
 */
TEST(ExchangeCorrelationEvaluationGrid, HeightsAreDistancesBetweenOppositeFaces) {
    const ExchangeCorrelationEvaluationGrid grid = skewed_grid();
    EXPECT_NEAR(grid.height_along(0), 24.0 / std::sqrt(40.0), 1e-14);
    EXPECT_NEAR(grid.height_along(1), 3.0, 1e-14);
    EXPECT_NEAR(grid.height_along(2), 2.0, 1e-14);

    const Real lattice_parameter = 10.0;
    const ExchangeCorrelationEvaluationGrid face_centred(
        {8, 8, 8},
        Matrix3x3({-0.5, 0.0, 0.5}, {0.0, 0.5, 0.5}, {-0.5, 0.5, 0.0}) * lattice_parameter);
    for (int direction = 0; direction < 3; ++direction) {
        EXPECT_NEAR(face_centred.height_along(direction), lattice_parameter / std::sqrt(3.0), 1e-12)
            << "direction " << direction;
    }
}
