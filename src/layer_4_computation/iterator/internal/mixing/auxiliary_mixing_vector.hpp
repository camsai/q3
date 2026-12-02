#pragma once

/**
 * AuxiliaryMixingVector — a self-consistent quantity other than the density,
 * mixed in the same step.
 *
 * Some Hamiltonians are built from more than the density: a quantity is
 * recomputed from the bands every iteration and fed back, closing a loop of
 * its own beside the density's. Mixing it separately — or damping it at a fixed
 * rate — hands that loop to a second solver that cannot see the first, so a
 * mode coupling the two converges at whatever rate the slower one allows.
 * Passed with the density instead, the vector becomes part of the state the
 * mixer extrapolates: a quasi-Newton mixer moves it with the same coefficients
 * as the density, from the same history.
 *
 * `input` and `output` are the vector's two sides of the iteration, exactly as
 * the densities are: what built this iteration's Hamiltonian, and what its
 * states produced. On return from a mixing step `output` holds the mixed
 * vector for the next one.
 *
 * Every process holds the whole vector. It is never divided the way the
 * density's reciprocal-space coefficients may be, so its terms of an inner
 * product are complete where they are computed.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// The two sides of the vector for one iteration, and its weight in the mixer's norm.
struct AuxiliaryMixingVector {
    std::vector<Real> input;
    std::vector<Real> output;
    /**
     * Weight of ‖output − input‖² in the residual norm a quasi-Newton mixer
     * minimizes, beside the density's own metric. Zero leaves the vector out of
     * that norm, so it follows the coefficients the density alone chose; a
     * positive weight lets the mixer see components of it the density cannot.
     */
    Real metric_weight{0.0};
};

} // namespace q3
