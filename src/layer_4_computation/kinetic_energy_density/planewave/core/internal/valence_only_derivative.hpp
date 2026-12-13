#pragma once

/**
 * PlanewaveValenceOnlyDensityDerivative — the part of what a derivative with
 * respect to τ implies, through the core charge's share of τ, that the valence
 * density feels and the core charge does not.
 *
 * A share of τ that depends on the valence density alone, as −W[ρ_valence]
 * does in the least τ a core charge can have, has slopes that are part of
 * V_xc, which the orbitals feel, and no part of what a core charge moved at a
 * fixed valence density feels. A core τ hands that part back apart from what
 * it pushes itself, as a density derivative and a gradient derivative on the
 * owned grid points, and the density that asked folds it into the potential
 * and keeps it, to give the potential a core charge feels
 * (PlanewaveExchangeCorrelationDensity::core_charge_potential_g()).
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"

namespace q3 {

/// ∂/∂ρ and ∂/∂∇ρ of the valence-only part of a share of τ, times ∂e/∂τ.
struct PlanewaveValenceOnlyDensityDerivative {
    /// d·∂(share)/∂ρ_valence at each owned grid point; empty when the share has no such part.
    std::vector<Real> density_derivative;
    /// d·∂(share)/∂∇ρ_valence there, whose divergence the potential takes.
    ExchangeCorrelationEvaluationVectorField gradient_derivative;

    /// Whether the share has no part that only the valence density feels.
    [[nodiscard]] bool empty() const {
        return density_derivative.empty();
    }
};

} // namespace q3
