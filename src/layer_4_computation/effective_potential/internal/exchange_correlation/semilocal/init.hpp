#pragma once

/**
 * SemilocalExchangeCorrelationFunctional — a functional evaluated point by point.
 *
 * Both things at once: an XCFunctional, so the SCF treats it like any other, and
 * a PointwiseExchangeCorrelation, so the consumers that work on their own sets of
 * points (the PAW one-center terms, the gradient-correction stress) can use it
 * directly. Its evaluate() does not walk the grid; it hands itself to the
 * evaluation, which knows its own points and how to take gradients on them.
 *
 * A concrete semilocal functional (LibXC's wrapper) derives from this and
 * implements the pointwise methods only.
 */

#include <optional>
#include <string>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"

namespace q3 {

/// Base of the functionals whose value at a point depends on that point alone.
class SemilocalExchangeCorrelationFunctional : public XCFunctional,
                                               public PointwiseExchangeCorrelation {
  public:
    /// Hand this functional to the evaluation as a point-by-point kernel.
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        return evaluation.integrate_pointwise(*this);
    }

    /// This functional itself: it is its own point-by-point form.
    [[nodiscard]] const PointwiseExchangeCorrelation& pointwise() const override {
        return *this;
    }

    /// Hand `receiver` this functional as the pointwise form without the kinetic energy density.
    void give_pointwise_form_to(PointwiseFormReceiver& receiver) const override {
        receiver.take(pointwise());
    }

    /// None: the stress's exchange-correlation terms are this functional's point-by-point ones.
    [[nodiscard]] std::optional<std::string> missing_stress_term() const override {
        return std::nullopt;
    }
};

} // namespace q3
