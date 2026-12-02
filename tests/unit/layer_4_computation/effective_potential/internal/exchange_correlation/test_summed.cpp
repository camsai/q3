#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/neighbour_coupling_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/summed.hpp"

using namespace q3;

namespace {

ExchangeCorrelationEvaluationGrid cubic_grid(int points_per_side, Real side) {
    const ExchangeCorrelationEvaluationGrid grid(
        {points_per_side, points_per_side, points_per_side},
        Matrix3x3({side, 0.0, 0.0}, {0.0, side, 0.0}, {0.0, 0.0, side}));
    return grid;
}

std::unique_ptr<XCFunctional> neighbour_coupling_functional(double coupling) {
    return std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
        "neighbour-coupling",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<NeighbourCouplingEnergyModel>(coupling));
}

} // namespace

/**
 * The two kinds of functional are evaluated into one evaluation: the
 * point-by-point term through integrate_pointwise(), the whole-cell term through
 * the derivatives it pushes, and the energies add.
 */
TEST(SummedExchangeCorrelationFunctional, AddsAPointwiseAndAWholeCellTerm) {
    const ExchangeCorrelationEvaluationGrid grid = cubic_grid(2, 4.0);
    std::vector<Real> density = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};

    RecordingExchangeCorrelationEvaluation correction_alone(grid, {density});
    const Real correction_energy = neighbour_coupling_functional(0.5)->evaluate(correction_alone);

    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(XCFunctionalFactory::create("PZ", 1));
    terms.push_back(neighbour_coupling_functional(0.5));
    const SummedExchangeCorrelationFunctional summed(std::move(terms));

    RecordingExchangeCorrelationEvaluation evaluation(grid, {density});
    evaluation.pointwise_energy = -1.25;
    const Real energy = summed.evaluate(evaluation);

    EXPECT_EQ(evaluation.number_of_pointwise_integrations, 1);
    EXPECT_DOUBLE_EQ(energy, -1.25 + correction_energy);
    EXPECT_EQ(evaluation.density_derivative_by_spin, correction_alone.density_derivative_by_spin);
}

TEST(SummedExchangeCorrelationFunctional, NameJoinsTheTermsInOrder) {
    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(XCFunctionalFactory::create("PZ", 1));
    terms.push_back(neighbour_coupling_functional(0.5));
    const std::string first_name = terms[0]->name();
    const SummedExchangeCorrelationFunctional summed(std::move(terms));
    EXPECT_EQ(summed.name(), first_name + " + neighbour-coupling");
}

/**
 * A sum's missing force terms are its terms': none when every term is complete,
 * every term's reason otherwise, in order. It never has a stress: the stress's
 * exchange-correlation terms need a point-by-point form, which a sum has not even
 * when every term has one, and a whole-cell model's own reason joins that one.
 */
TEST(SummedExchangeCorrelationFunctional, MissingTermsAreTheTerms) {
    std::vector<std::unique_ptr<XCFunctional>> complete;
    complete.push_back(XCFunctionalFactory::create("PZ", 1));
    complete.push_back(XCFunctionalFactory::create("PZ", 1));
    const SummedExchangeCorrelationFunctional two_local_terms(std::move(complete));
    EXPECT_EQ(two_local_terms.missing_force_term(), std::nullopt);
    const std::optional<std::string> no_pointwise_form = two_local_terms.missing_stress_term();
    ASSERT_TRUE(no_pointwise_form.has_value());
    EXPECT_NE(no_pointwise_form->find("point-by-point"), std::string::npos) << *no_pointwise_form;
    EXPECT_EQ(XCFunctionalFactory::create("PZ", 1)->missing_stress_term(), std::nullopt);

    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(XCFunctionalFactory::create("PZ", 1));
    terms.push_back(neighbour_coupling_functional(0.5));
    terms.push_back(neighbour_coupling_functional(0.2));
    const SummedExchangeCorrelationFunctional with_models(std::move(terms));
    EXPECT_EQ(with_models.missing_force_term(), std::nullopt);
    const std::optional<std::string> missing_stress = with_models.missing_stress_term();
    ASSERT_TRUE(missing_stress.has_value());
    EXPECT_NE(missing_stress->find("; "), std::string::npos) << *missing_stress;
    EXPECT_NE(missing_stress->find("neighbour-coupling"), std::string::npos) << *missing_stress;
}

TEST(SummedExchangeCorrelationFunctional, HasNoPointwiseFormAndNeedsATerm) {
    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(XCFunctionalFactory::create("PZ", 1));
    const SummedExchangeCorrelationFunctional summed(std::move(terms));
    EXPECT_THROW((void)summed.pointwise(), std::runtime_error);

    EXPECT_THROW(SummedExchangeCorrelationFunctional({}), std::invalid_argument);
}
