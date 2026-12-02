#pragma once

/**
 * ExchangeCorrelationEvaluationKineticEnergyDensity — the τ a functional may read, and
 * where its derivative with respect to τ goes.
 *
 * The meta-GGA ingredient is different from the density in one respect that
 * shapes this class: the derivative ∂e/∂τ is not a local potential. It enters
 * the Hamiltonian as −½∇·(v_τ∇ψ), a term the SCF has to apply to every orbital.
 * A context that can supply τ but cannot apply that term must not quietly drop
 * it, so reading τ and returning ∂e/∂τ are two halves of one object, and what
 * an evaluation does with them is chosen by which implementation it is given:
 *
 *   DetachedExchangeCorrelationEvaluationKineticEnergyDensity   holds τ computed beforehand and
 * keeps the derivative for the caller: a one-off evaluation on a fixed density
 *   PlanewaveKineticEnergyDensitySource   the τ of a running SCF, whose derivative the Hamiltonian
 *                                         applies (see kinetic_energy_density/planewave/source/)
 *
 * τ is in Hartree per bohr³ (½ Σ f |∇ψ|²), the convention meta-GGAs are defined
 * in. For an unpolarized evaluation the one channel is the total over spins.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// Source of τ and sink of ∂e/∂τ for one exchange-correlation evaluation.
class ExchangeCorrelationEvaluationKineticEnergyDensity {
  public:
    virtual ~ExchangeCorrelationEvaluationKineticEnergyDensity() = default;

    /// τ of one spin channel on the owned grid points.
    [[nodiscard]] virtual const std::vector<Real>& values(int spin_index) const = 0;

    /// Add ∂e/∂τ_σ (energy in Rydberg per Hartree-convention τ) on the owned grid points.
    virtual void add_derivative(int spin_index, const std::vector<Real>& derivative) = 0;
};

} // namespace q3
