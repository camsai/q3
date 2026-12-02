/**
 * DetachedExchangeCorrelationEvaluationKineticEnergyDensity: the τ it was given comes
 * back per spin channel, and the derivatives a functional returns add up per channel.
 */

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/detached.hpp"

using namespace q3;

TEST(DetachedExchangeCorrelationEvaluationKineticEnergyDensity, HandsBackTheTauOfEachSpin) {
    const std::vector<Real> spin_up = {0.1, 0.2, 0.3};
    const std::vector<Real> spin_down = {0.4, 0.5, 0.6};
    const DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic_energy_density(
        {spin_up, spin_down});

    EXPECT_EQ(kinetic_energy_density.values(0), spin_up);
    EXPECT_EQ(kinetic_energy_density.values(1), spin_down);
}

TEST(DetachedExchangeCorrelationEvaluationKineticEnergyDensity, TheDerivativeStartsAtZero) {
    const DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic_energy_density(
        {{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}});

    const std::vector<std::vector<Real>> expected = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    EXPECT_EQ(kinetic_energy_density.derivative_by_spin(), expected);
}

TEST(DetachedExchangeCorrelationEvaluationKineticEnergyDensity,
     AccumulatesTheDerivativesOfEachSpin) {
    DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic_energy_density(
        {{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}});

    // Exchange and correlation each add theirs; the values are exact in binary.
    kinetic_energy_density.add_derivative(0, {1.0, 2.0, 3.0});
    kinetic_energy_density.add_derivative(1, {-1.0, -2.0, -4.0});
    kinetic_energy_density.add_derivative(0, {0.5, 0.25, 0.125});

    const std::vector<std::vector<Real>> expected = {{1.5, 2.25, 3.125}, {-1.0, -2.0, -4.0}};
    EXPECT_EQ(kinetic_energy_density.derivative_by_spin(), expected);
}

TEST(DetachedExchangeCorrelationEvaluationKineticEnergyDensity, AddingADerivativeLeavesTauAlone) {
    const std::vector<Real> tau = {0.1, 0.2, 0.3};
    DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic_energy_density({tau});

    kinetic_energy_density.add_derivative(0, {1.0, 2.0, 3.0});

    EXPECT_EQ(kinetic_energy_density.values(0), tau);
}

TEST(DetachedExchangeCorrelationEvaluationKineticEnergyDensity,
     RefusesADerivativeThatDoesNotCoverTheGrid) {
    DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic_energy_density(
        {{0.1, 0.2, 0.3}});

    EXPECT_THROW(kinetic_energy_density.add_derivative(0, {1.0, 2.0}), std::invalid_argument);
    const std::vector<std::vector<Real>> untouched = {{0.0, 0.0, 0.0}};
    EXPECT_EQ(kinetic_energy_density.derivative_by_spin(), untouched);
}

/// The interface is enough to read τ and to return its derivative.
TEST(DetachedExchangeCorrelationEvaluationKineticEnergyDensity, ServesThroughTheInterface) {
    DetachedExchangeCorrelationEvaluationKineticEnergyDensity detached({{0.1, 0.2}});
    ExchangeCorrelationEvaluationKineticEnergyDensity& kinetic_energy_density = detached;

    kinetic_energy_density.add_derivative(0, kinetic_energy_density.values(0));

    const std::vector<std::vector<Real>> expected = {{0.1, 0.2}};
    EXPECT_EQ(detached.derivative_by_spin(), expected);
}
