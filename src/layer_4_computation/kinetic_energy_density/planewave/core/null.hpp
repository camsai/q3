#pragma once

/**
 * NullPlanewaveCoreKineticEnergyDensity — the core τ of a run whose functional
 * does not read τ.
 *
 * Such a functional never reads τ, so the core-corrected density never asks
 * the core charge for its share, nor hands it a derivative: this variant is
 * never asked, and builds nothing. A functional that did ask was misdeclared
 * (XCFunctional::reads_kinetic_energy_density()), or is a functional of τ
 * evaluated once on this run's calculator
 * (PlanewaveEffectivePotentialCalculator::evaluate_exchange_correlation_energy()),
 * and is refused here, as the null τ source refuses it.
 */

#include <stdexcept>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"

namespace q3 {

/// No core τ: the core charge of a run whose functional reads none.
class NullPlanewaveCoreKineticEnergyDensity : public PlanewaveCoreKineticEnergyDensity {
  public:
    /// Refused: the run's functional declared that it does not read τ.
    void add_share(int /*spin_index*/,
                   PlanewaveExchangeCorrelationDensity& /*seen*/,
                   PlanewaveExchangeCorrelationDensity& /*valence*/,
                   std::vector<Real>& /*kinetic_energy_density*/) const override {
        throw std::logic_error(reason());
    }

    /// Refused, for the same reason.
    [[nodiscard]] PlanewaveValenceOnlyDensityDerivative
    push_share_derivative(int /*spin_index*/,
                          PlanewaveExchangeCorrelationDensity& /*seen*/,
                          PlanewaveExchangeCorrelationDensity& /*valence*/,
                          const std::vector<Real>& /*derivative*/,
                          ExchangeCorrelationEvaluation& /*evaluation*/) const override {
        throw std::logic_error(reason());
    }

  private:
    /// The one message both refusals give: who asked, and why there is nothing to give.
    [[nodiscard]] static const char* reason() {
        return "The kinetic energy density of the core charge was asked for by a functional "
               "evaluated on an effective potential calculator built for a functional that "
               "does not read the kinetic energy density, which gives its core charge none.";
    }
};

} // namespace q3
