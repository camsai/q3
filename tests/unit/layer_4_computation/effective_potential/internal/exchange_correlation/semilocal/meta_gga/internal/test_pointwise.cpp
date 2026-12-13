/**
 * The layout a pointwise meta-GGA states: how many gradient products ∇ρ_a·∇ρ_b
 * a point has for a number of spin channels.
 */

#include <gtest/gtest.h>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"

using namespace q3;

TEST(PointwiseMetaGGAExchangeCorrelation, HasOneGradientProductUnpolarizedAndThreePolarized) {
    // The pairs (a, b) with a <= b: (00), and (↑↑), (↑↓), (↓↓).
    EXPECT_EQ(PointwiseMetaGGAExchangeCorrelation::number_of_gradient_products(1), 1u);
    EXPECT_EQ(PointwiseMetaGGAExchangeCorrelation::number_of_gradient_products(2), 3u);
}
