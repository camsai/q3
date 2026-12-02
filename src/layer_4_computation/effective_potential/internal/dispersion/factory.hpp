#pragma once

/**
 * Factory for DispersionCalculator implementations.
 *
 * Resolves the input's dispersion-correction name (InputData::
 * dispersion_correction / YAML `model.dispersion`) to a concrete scheme,
 * mirroring the mixing and smearing factories. "none" (or empty) resolves to
 * NullDispersionCalculator so call sites need no branching; unknown names
 * fail loudly rather than silently running without the correction the user
 * asked for. Adding a scheme = one new class implementing
 * DispersionCalculator + one case here.
 *
 * A D3 correction's damping parameters are fitted to one exchange-correlation
 * functional, so the factory is given the run's functional and hands out a
 * scheme only when its parameters are the set that functional is meant to be
 * used with (XCFunctional::dispersion_parameter_set()). `d3bj` holds PBE's
 * alone: with any other functional it is refused rather than run with PBE's
 * parameters, which is what it silently did before. "none" needs no
 * parameters and is accepted with every functional.
 */

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_4_computation/effective_potential/internal/dispersion/d3bj.hpp"
#include "layer_4_computation/effective_potential/internal/dispersion/init.hpp"
#include "layer_4_computation/effective_potential/internal/dispersion/null.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"

namespace q3 {

/// The scheme called `dispersion_correction` for `functional` on `crystal_structure`.
[[nodiscard]] inline std::unique_ptr<DispersionCalculator>
create_dispersion_calculator(const std::string& dispersion_correction,
                             const XCFunctional& functional,
                             const Crystal& crystal_structure) {
    if (dispersion_correction.empty() || dispersion_correction == "none") {
        return std::make_unique<NullDispersionCalculator>(crystal_structure);
    }
    if (dispersion_correction == "d3bj") {
        const std::optional<std::string> wanted_parameter_set =
            functional.dispersion_parameter_set();
        if (wanted_parameter_set != D3BJDispersionCalculator::parameter_set()) {
            throw std::runtime_error(
                "Dispersion correction 'd3bj' is implemented with the damping parameters of '" +
                D3BJDispersionCalculator::parameter_set() +
                "' alone, and the exchange-correlation functional '" + functional.name() + "' " +
                (wanted_parameter_set
                     ? "is meant to be used with the '" + *wanted_parameter_set + "' set"
                     : std::string("names no dispersion parameter set")) +
                ", so the correction would be the wrong one for it. Set the dispersion "
                "correction to 'none', or use the functional 'pbe'.");
        }
        return std::make_unique<D3BJDispersionCalculator>(crystal_structure);
    }
    throw std::runtime_error("Unknown dispersion correction '" + dispersion_correction +
                             "'. Supported: none, d3bj");
}

} // namespace q3
