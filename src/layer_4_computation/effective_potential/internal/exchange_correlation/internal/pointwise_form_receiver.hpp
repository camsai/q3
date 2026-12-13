#pragma once

/**
 * PointwiseFormReceiver — what takes a functional in its pointwise form.
 *
 * A consumer that evaluates a functional on points of its own (the PAW
 * one-center terms on their radial grids) needs it pointwise, and there are
 * two such forms: one that reads the density and its gradient, and one that
 * reads the kinetic energy density as well. Which one a functional has is the
 * functional's to say, so the consumer does not ask: it hands a receiver to
 * XCFunctional::give_pointwise_form_to(), and the functional calls the take()
 * that fits, or refuse() when it has neither form. The receiver words that
 * refusal, since only it knows what the form was wanted for.
 */

#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"

namespace q3 {

/// Receives a functional's pointwise form, whichever it is.
class PointwiseFormReceiver {
  public:
    virtual ~PointwiseFormReceiver() = default;

    /// A functional of the density and its gradient; borrowed beyond the call.
    virtual void take(const PointwiseExchangeCorrelation& functional) = 0;

    /// A functional that also reads the kinetic energy density; borrowed beyond the call.
    virtual void take(const PointwiseMetaGGAExchangeCorrelation& functional) = 0;

    /// The functional named `functional_name` has neither form: refuse it, saying what for.
    virtual void refuse(const std::string& functional_name) = 0;
};

} // namespace q3
