#pragma once

/**
 * ExchangeCorrelationFunctionalRequest — what the input asked a registered functional for.
 *
 * `model.functional: <name>:<arguments>` selects the registry entry answering to
 * `<name>` and hands it the rest. What the arguments mean is the entry's own
 * business -- a model version, a variant, nothing at all -- so they travel as
 * text. The factory passes them on as it received them, but an input file's
 * functional name is lower-cased by the parser before it gets here, so arguments
 * must not carry anything case-sensitive (a file path, for one).
 */

#include <string>

namespace q3 {

/// The arguments and spin mode a registered functional is built for.
struct ExchangeCorrelationFunctionalRequest {
    /// Everything after the first ':' of the functional's name; empty when there is none.
    std::string arguments;
    /// 1 for an unpolarized run, 2 for a collinear spin-polarized one.
    int number_of_spin_components{1};
};

} // namespace q3
