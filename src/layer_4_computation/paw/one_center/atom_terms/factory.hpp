#pragma once

/**
 * create_one_center_atom_terms() — the one place a run's functional is matched
 * to how the one-center terms evaluate it.
 *
 * The functional is asked for its pointwise form
 * (XCFunctional::give_pointwise_form_to()) and gives the one it has: a
 * functional of the density and its gradient gets PointwiseOneCenterAtomTerms,
 * one that reads the kinetic energy density MetaGGAOneCenterAtomTerms. A
 * functional with neither form, which couples distant points, says so, and the
 * receiver refuses it by name, so a PAW run with it stops before anything is
 * built.
 */

#include <memory>
#include <stdexcept>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/form_receiver.hpp"

namespace q3 {
namespace paw_one_center {

/// The one-center evaluation that fits `functional`, which is borrowed by the result.
inline std::unique_ptr<OneCenterAtomTerms>
create_one_center_atom_terms(const XCFunctional& functional) {
    OneCenterAtomTermsFormReceiver receiver;
    functional.give_pointwise_form_to(receiver);
    std::unique_ptr<OneCenterAtomTerms> atom_terms = receiver.release();
    if (!atom_terms) {
        throw std::logic_error("The exchange-correlation functional '" + functional.name() +
                               "' handed over no point-by-point form and did not refuse.");
    }
    return atom_terms;
}

} // namespace paw_one_center
} // namespace q3
