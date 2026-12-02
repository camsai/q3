#pragma once

/**
 * NamedFactory — a registry entry that only builds one implementation.
 *
 * Some plug-in points need nothing from an implementation beyond a name and a
 * way to construct it: a volumetric file format, a PAW one-centre convention.
 * This entry carries exactly that, so each implementation does not need an
 * entry class of its own. A plug-in point whose implementations are built for
 * a request (an exchange-correlation functional, built for a spin mode and its
 * own arguments) names the request's type in `Arguments`, and create() passes
 * it on. See utils/registry.hpp for how entries are found.
 */

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace q3 {

/// A registry entry that builds one implementation of `Product` from `Arguments`.
template <typename Product, typename... Arguments> class NamedFactory {
  public:
    using Builder = std::function<std::unique_ptr<Product>(Arguments...)>;

    /// An entry answering to `names` (the first is canonical) that builds with `builder`.
    NamedFactory(std::vector<std::string> names, Builder builder)
        : names_(std::move(names)), builder_(std::move(builder)) {}

    /// The names this entry answers to; the first is canonical.
    [[nodiscard]] const std::vector<std::string>& names() const {
        return names_;
    }

    /// A newly built implementation, for `arguments`.
    [[nodiscard]] std::unique_ptr<Product> create(Arguments... arguments) const {
        return builder_(std::forward<Arguments>(arguments)...);
    }

  private:
    std::vector<std::string> names_;
    Builder builder_;
};

} // namespace q3
