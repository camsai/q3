#pragma once

/**
 * ExchangeCorrelationEvaluationVectorField — a Cartesian vector at every grid point.
 *
 * The shape both the density gradient and the derivative of the energy with
 * respect to it take: three arrays, one per Cartesian component, each over the
 * grid points this process owns.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// Cartesian components of a vector field on the owned grid points.
struct ExchangeCorrelationEvaluationVectorField {
    std::vector<Real> x;
    std::vector<Real> y;
    std::vector<Real> z;
};

} // namespace q3
