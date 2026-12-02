#pragma once

/**
 * The exchange-correlation functional registry: functionals selected by name
 * that are not LibXC's.
 *
 * XCFunctionalFactory looks `model.functional` up here first and falls through
 * to the LibXC forms when no entry answers. Core registers nothing: every LDA
 * and GGA it supports is LibXC's, reached by the factory's own names. A
 * build-time add-on adds its functional -- typically a
 * MachineLearnedExchangeCorrelationFunctional with its feature builder and model
 * -- under its own name from its registration function, which every entry point
 * runs before it reads input. Names are matched in lower case, and the entry
 * stores them that way (RegisteredExchangeCorrelationFunctional).
 */

#include "layer_4_computation/effective_potential/internal/exchange_correlation/registry/functional.hpp"
#include "utils/registry.hpp"

namespace q3 {

/// The registry XCFunctionalFactory consults before the LibXC forms.
inline Registry<RegisteredExchangeCorrelationFunctional>&
exchange_correlation_functional_registry() {
    static Registry<RegisteredExchangeCorrelationFunctional> registry;
    return registry;
}

} // namespace q3
