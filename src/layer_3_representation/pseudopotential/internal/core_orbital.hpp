#pragma once

/**
 * Core orbital of a PAW dataset.
 *
 * One orbital of the frozen core the dataset was generated with: a closed
 * shell of the generating atom that the calculation never varies. The
 * all-electron core density is the sum of these orbitals' densities, which is
 * how a reader can check it holds the right ones; what only the orbitals give
 * is the core's kinetic energy density, which the density does not determine.
 *
 * Stored r-weighted, r·φ(r), on the dataset's radial grid, like the partial
 * waves, and normalized so that ∫ (r·φ)² dr = 1.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// A single frozen-core orbital, tabulated as r·φ(r) on the radial grid.
struct CoreOrbital {
    /**
     * The shell's principal quantum number n, as the dataset states it: with
     * l, what names the shell, and what a reader checks l against (l < n).
     */
    int principal_quantum_number{};
    /// The shell's angular momentum l; the closed shell holds 2(2l + 1) electrons.
    int angular_momentum{};
    std::vector<Real> radial_values; // r * phi(r)
};

} // namespace q3
