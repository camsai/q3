#pragma once

/**
 * join_strings() — two optional strings as one.
 */

#include <optional>
#include <string>

namespace q3 {

/**
 * `first` and `second` with `separator` between them. An absent string adds
 * nothing, and two absent strings give an absent one.
 */
[[nodiscard]] inline std::optional<std::string>
join_strings(const std::optional<std::string>& first,
             const std::optional<std::string>& second,
             const std::string& separator = "; ") {
    if (!second) {
        return first;
    }
    if (!first) {
        return second;
    }
    return *first + separator + *second;
}

} // namespace q3
