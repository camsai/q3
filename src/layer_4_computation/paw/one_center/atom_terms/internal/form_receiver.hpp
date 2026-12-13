#pragma once

/**
 * OneCenterAtomTermsFormReceiver — builds the OneCenterAtomTerms variant for
 * the pointwise form a functional hands over.
 *
 * The receiver create_one_center_atom_terms() gives to
 * XCFunctional::give_pointwise_form_to(): the functional calls the take()
 * that fits what it reads, and that call picks the variant, or refuse() when
 * it has neither form, which stops a PAW run with it before anything is
 * built. No test of the functional's kind appears on either side.
 */

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/pointwise_form_receiver.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/meta_gga.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/pointwise.hpp"

namespace q3 {
namespace paw_one_center {

/// Receives a functional's pointwise form and builds the matching variant.
class OneCenterAtomTermsFormReceiver : public PointwiseFormReceiver {
  public:
    /// A functional of the density and its gradient: the pointwise variant.
    void take(const PointwiseExchangeCorrelation& functional) override {
        atom_terms_ = std::make_unique<PointwiseOneCenterAtomTerms>(functional);
    }

    /// A functional that reads the kinetic energy density: the variant that builds τ.
    void take(const PointwiseMetaGGAExchangeCorrelation& functional) override {
        atom_terms_ = std::make_unique<MetaGGAOneCenterAtomTerms>(functional);
    }

    /**
     * A functional that couples distant points, which the one-center terms
     * cannot evaluate on their radial grids. Datasets without one-center terms
     * evaluate it on the plane-wave grid alone.
     */
    void refuse(const std::string& functional_name) override {
        throw std::runtime_error(
            "The exchange-correlation functional '" + functional_name +
            "' has no point-by-point form, which the PAW one-center terms evaluate it in: use "
            "norm-conserving or ultrasoft pseudopotentials with it.");
    }

    /// The variant built by the last take(); empty when none was called.
    [[nodiscard]] std::unique_ptr<OneCenterAtomTerms> release() {
        return std::move(atom_terms_);
    }

  private:
    std::unique_ptr<OneCenterAtomTerms> atom_terms_;
};

} // namespace paw_one_center
} // namespace q3
