#pragma once

/**
 * MetaGGAExchangeCorrelationFunctional — a semilocal functional that also reads
 * the kinetic energy density τ.
 *
 * A meta-GGA is semilocal: its energy density at a point depends on ρ, ∇ρ and τ
 * at that point alone. τ is built from the orbitals, but it is still a field on
 * the grid, read point by point, so nothing couples distant points. What sets a
 * meta-GGA apart from SemilocalExchangeCorrelationFunctional is that third input:
 * the point-by-point contract (PointwiseExchangeCorrelation) has no τ, so a
 * meta-GGA cannot be one, and evaluates through ExchangeCorrelationEvaluation
 * instead, pushing ∂e/∂ρ, ∂e/∂(∇ρ) and ∂e/∂τ.
 *
 * This base states what follows for every meta-GGA, whoever evaluates it:
 *
 *  - it reads τ, so every evaluate() pushes a τ derivative and the run applies
 *    the Hamiltonian term −½∇·(v_τ∇ψ) (XCFunctional::reads_kinetic_energy_density());
 *  - it has no point-by-point form, so the PAW one-center terms refuse it, with
 *    the τ reason;
 *  - it has no stress yet: the τ part of the strain derivative is not implemented.
 *
 * A concrete meta-GGA (LibXC's, in libxc.hpp) implements evaluate() and name().
 */

#include <optional>
#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"

namespace q3 {

/// Base of the semilocal functionals that read ρ, ∇ρ and τ at each point.
class MetaGGAExchangeCorrelationFunctional : public XCFunctional {
  public:
    /// Refused, with the reason: the point-by-point contract has no τ input.
    [[nodiscard]] const PointwiseExchangeCorrelation& pointwise() const override {
        throw std::runtime_error(
            "The exchange-correlation functional '" + name() +
            "' is a meta-GGA: it reads the kinetic energy density, for which the "
            "point-by-point form the PAW one-center terms need has no input: use "
            "norm-conserving pseudopotentials with it.");
    }

    /// Always: every evaluate() pushes ∂e/∂τ.
    [[nodiscard]] bool reads_kinetic_energy_density() const override {
        return true;
    }

    /// The τ part of the strain derivative is not implemented.
    [[nodiscard]] std::optional<std::string> missing_stress_term() const override {
        return "the meta-GGA '" + name() +
               "' has no stress: the kinetic-energy-density part of its strain derivative is "
               "not implemented, so no stress tensor is computed";
    }
};

} // namespace q3
