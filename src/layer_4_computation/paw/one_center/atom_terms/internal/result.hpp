#pragma once

/**
 * OneCenterAtomResult — one atom's one-center energies and D corrections.
 *
 * What OneCenterAtomTerms::compute() returns, per spin channel: the two
 * branches' energies and potentials, and (D¹ − D̃¹) as a dense matrix over the
 * atom's expanded channels. As everywhere in the one-center terms, the Hartree
 * and exchange-correlation energies of a spin-polarized atom are recorded on
 * channel 0 and left at zero on channel 1, so that summing total() over the
 * channels counts each once.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"

namespace q3 {
namespace paw_one_center {

/// Energies and D corrections of one atom, one entry per spin channel.
struct OneCenterAtomResult {
    std::vector<OneCenterEnergy> energies;
    /// [spin][i * channels + j], before the convention's correction.
    std::vector<std::vector<Real>> d_matrices;
};

} // namespace paw_one_center
} // namespace q3
