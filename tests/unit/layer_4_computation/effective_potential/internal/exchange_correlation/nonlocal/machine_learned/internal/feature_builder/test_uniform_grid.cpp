#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"

using namespace q3;

namespace {

ExchangeCorrelationEvaluationGrid test_grid() {
    return ExchangeCorrelationEvaluationGrid(
        {2, 3, 1}, Matrix3x3({4.0, 0.0, 0.0}, {0.5, 3.0, 0.0}, {0.0, 0.0, 2.0}));
}

} // namespace

/// The feature tensors carry the density per spin in grid order, and the lattice by rows.
TEST(UniformGridExchangeCorrelationFeatureBuilder, BuildsDensityAndLatticeTensors) {
    const std::vector<Real> density_up = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const std::vector<Real> density_down = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    RecordingExchangeCorrelationEvaluation evaluation(test_grid(), {density_up, density_down});

    const NamedTensorSet features =
        UniformGridExchangeCorrelationFeatureBuilder().build(evaluation);

    const NamedTensor& density = features.at("density");
    EXPECT_EQ(density.shape, (std::vector<std::size_t>{2, 2, 3, 1}));
    EXPECT_EQ(density.values,
              (std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6}));

    const NamedTensor& lattice = features.at("lattice_vectors");
    EXPECT_EQ(lattice.shape, (std::vector<std::size_t>{3, 3}));
    EXPECT_EQ(lattice.values, (std::vector<double>{4.0, 0.0, 0.0, 0.5, 3.0, 0.0, 0.0, 0.0, 2.0}));
}

/**
 * ∂E/∂ρ_i of a grid-valued energy is the functional derivative times the
 * point's weight; the potential receives it divided by that weight (24/6 = 4).
 */
TEST(UniformGridExchangeCorrelationFeatureBuilder, PullBackDividesByThePointVolume) {
    RecordingExchangeCorrelationEvaluation evaluation(
        test_grid(), {std::vector<Real>(6, 1.0), std::vector<Real>(6, 1.0)});

    NamedTensorSet gradients;
    gradients.add({"density",
                   {2, 2, 3, 1},
                   {4.0, 8.0, 12.0, 16.0, 20.0, 24.0, -4.0, -8.0, -12.0, -16.0, -20.0, -24.0}});
    UniformGridExchangeCorrelationFeatureBuilder().pull_back(gradients, evaluation);

    EXPECT_EQ(evaluation.density_derivative_by_spin[0],
              (std::vector<Real>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}));
    EXPECT_EQ(evaluation.density_derivative_by_spin[1],
              (std::vector<Real>{-1.0, -2.0, -3.0, -4.0, -5.0, -6.0}));
}

/// A model that returns no density gradient, or one of the wrong size, is refused.
TEST(UniformGridExchangeCorrelationFeatureBuilder, RefusesAMissingOrMisshapenGradient) {
    RecordingExchangeCorrelationEvaluation evaluation(test_grid(), {std::vector<Real>(6, 1.0)});
    const UniformGridExchangeCorrelationFeatureBuilder builder;

    EXPECT_THROW(builder.pull_back(NamedTensorSet(), evaluation), std::out_of_range);

    NamedTensorSet short_gradient;
    short_gradient.add({"density", {1, 2, 2, 1}, {1.0, 2.0, 3.0, 4.0}});
    EXPECT_THROW(builder.pull_back(short_gradient, evaluation), std::invalid_argument);
}
