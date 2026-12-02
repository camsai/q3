#pragma once

/**
 * RegisteredExchangeCorrelationFunctional — a registry entry that builds a functional.
 *
 * The entry type of exchange_correlation_functional_registry(): the names a
 * functional answers to in `model.functional`, and how to build it from the
 * request. It is a NamedFactory whose builder takes the request (a functional is
 * built for a spin mode and may carry arguments of its own), with one rule of its
 * own: XCFunctionalFactory matches names in lower case, so the names are stored
 * that way whatever case they were registered in.
 */

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/registry/request.hpp"
#include "utils/named_factory.hpp"

namespace q3 {

/// A named builder of one exchange-correlation functional, answering to its names in lower case.
class RegisteredExchangeCorrelationFunctional
    : public NamedFactory<XCFunctional, const ExchangeCorrelationFunctionalRequest&> {
  public:
    /// An entry answering to `names` (the first is canonical) that builds with `builder`.
    RegisteredExchangeCorrelationFunctional(std::vector<std::string> names, Builder builder)
        : NamedFactory(lower_cased(std::move(names)), std::move(builder)) {}

  private:
    /// `names`, each in lower case: the form XCFunctionalFactory looks a name up in.
    [[nodiscard]] static std::vector<std::string> lower_cased(std::vector<std::string> names) {
        for (std::string& name : names) {
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char character) {
                return static_cast<char>(std::tolower(character));
            });
        }
        return names;
    }
};

} // namespace q3
