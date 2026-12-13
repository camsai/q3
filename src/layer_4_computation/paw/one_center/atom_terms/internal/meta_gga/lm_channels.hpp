#pragma once

/**
 * LmChannels — the radial functions of an angular expansion, as the meta-GGA
 * one-center terms pass them around: one per (l, m) of the density, on the
 * dataset's radial mesh.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {
namespace paw_one_center {

/// lm channels of one spin channel, [lm][radial point].
using LmChannels = std::vector<std::vector<Real>>;
/// The lm channels of each spin channel, borrowed.
using LmChannelsBySpin = std::vector<const LmChannels*>;

} // namespace paw_one_center
} // namespace q3
