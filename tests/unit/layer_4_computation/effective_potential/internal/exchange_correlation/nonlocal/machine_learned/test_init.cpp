#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/neighbour_coupling_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_energy_model.hpp"

using namespace q3;

namespace {

ExchangeCorrelationEvaluationGrid test_grid() {
    return ExchangeCorrelationEvaluationGrid(
        {3, 2, 2}, Matrix3x3({6.0, 0.0, 0.0}, {0.0, 4.0, 0.0}, {0.0, 0.0, 4.0}));
}

std::vector<Real> test_density() {
    std::vector<Real> density(12);
    for (std::size_t point_index = 0; point_index < density.size(); ++point_index) {
        density[point_index] = 0.02 + 0.005 * static_cast<Real>(point_index);
    }
    return density;
}

} // namespace

/**
 * LDA exchange run as a model must give LDA exchange: E_x in Rydberg is twice
 * the Hartree value, and the potential is −2 (3/π)^(1/3) ρ^(1/3) Rydberg at
 * every point. This pins both conversions between a model's output and V_xc.
 */
TEST(MachineLearnedExchangeCorrelationFunctional, SlaterExchangeModelGivesSlaterExchange) {
    const std::vector<Real> density = test_density();
    RecordingExchangeCorrelationEvaluation evaluation(test_grid(), {density});
    const MachineLearnedExchangeCorrelationFunctional functional(
        "slater",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<SlaterExchangeEnergyModel>());

    const Real energy = functional.evaluate(evaluation);

    const Real prefactor = std::cbrt(3.0 / constants::pi);
    const Real point_volume = 96.0 / 12.0;
    Real expected_energy = 0.0;
    for (std::size_t point_index = 0; point_index < density.size(); ++point_index) {
        expected_energy -=
            2.0 * 0.75 * prefactor * std::pow(density[point_index], 4.0 / 3.0) * point_volume;
        EXPECT_NEAR(evaluation.density_derivative_by_spin[0][point_index],
                    -2.0 * prefactor * std::cbrt(density[point_index]),
                    1e-14);
    }
    EXPECT_NEAR(energy, expected_energy, 1e-14);
    EXPECT_EQ(functional.name(), "slater");
}

/**
 * The potential a functional pushes must be the derivative of the energy it
 * returns: E[ρ + δ at one point] − E[ρ − δ] = 2 δ · V(point) · point volume.
 * The neighbour-coupling model is quadratic, so the central difference is exact
 * up to rounding -- for a model that couples different grid points.
 */
TEST(MachineLearnedExchangeCorrelationFunctional, PotentialIsTheDerivativeOfTheEnergy) {
    const MachineLearnedExchangeCorrelationFunctional functional(
        "neighbour-coupling",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<NeighbourCouplingEnergyModel>(0.7));
    const ExchangeCorrelationEvaluationGrid grid = test_grid();
    const std::vector<std::vector<Real>> density = {test_density(), test_density()};
    const Real point_volume = grid.point_volume();
    const Real step = 1e-3;

    RecordingExchangeCorrelationEvaluation reference(grid, density);
    (void)functional.evaluate(reference);

    for (int spin_index = 0; spin_index < 2; ++spin_index) {
        for (std::size_t point_index = 0; point_index < 12; ++point_index) {
            auto raised = density;
            auto lowered = density;
            raised[spin_index][point_index] += step;
            lowered[spin_index][point_index] -= step;
            RecordingExchangeCorrelationEvaluation raised_evaluation(grid, raised);
            RecordingExchangeCorrelationEvaluation lowered_evaluation(grid, lowered);
            const Real difference =
                functional.evaluate(raised_evaluation) - functional.evaluate(lowered_evaluation);
            EXPECT_NEAR(difference / (2.0 * step * point_volume),
                        reference.density_derivative_by_spin[spin_index][point_index],
                        1e-10)
                << "spin " << spin_index << ", point " << point_index;
        }
    }
}

TEST(MachineLearnedExchangeCorrelationFunctional, NeedsBothCollaborators) {
    EXPECT_THROW(MachineLearnedExchangeCorrelationFunctional(
                     "incomplete", nullptr, std::make_unique<SlaterExchangeEnergyModel>()),
                 std::invalid_argument);
    EXPECT_THROW(MachineLearnedExchangeCorrelationFunctional(
                     "incomplete",
                     std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
                     nullptr),
                 std::invalid_argument);
}

/// The dispersion parameter set a model was trained with is the one given at construction.
TEST(MachineLearnedExchangeCorrelationFunctional, ReportsTheDispersionParameterSetItWasGiven) {
    const MachineLearnedExchangeCorrelationFunctional without(
        "without-a-set",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<SlaterExchangeEnergyModel>());
    EXPECT_FALSE(without.dispersion_parameter_set().has_value());

    const MachineLearnedExchangeCorrelationFunctional with(
        "with-a-set",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<SlaterExchangeEnergyModel>(),
        "b3lyp5");
    EXPECT_EQ(with.dispersion_parameter_set(), std::optional<std::string>("b3lyp5"));
}
