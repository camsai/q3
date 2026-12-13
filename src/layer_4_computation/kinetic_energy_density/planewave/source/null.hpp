#pragma once

/**
 * NullPlanewaveKineticEnergyDensitySource — the τ of a run whose
 * functional does not read it.
 *
 * Every cycle hook does nothing: no τ is built, no v_τ reaches a solver (so the
 * applicator keeps its null term), ∫ v_τ τ is zero and a checkpoint carries
 * neither field, which keeps it at the version before them. τ itself is never
 * asked for; a functional that did ask was misdeclared, and is refused, here
 * and by the detached copy a one-off evaluation reads, which is another null
 * source.
 */

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// No τ, no v_τ: the SCF of a functional of the density and its gradient alone.
class NullPlanewaveKineticEnergyDensitySource : public PlanewaveKineticEnergyDensitySource {
  public:
    /// Refused: the functional declared that it does not read τ.
    [[nodiscard]] const std::vector<Real>& values(int /*spin_index*/) const override {
        throw std::logic_error(reason());
    }

    /// Refused, for the same reason.
    void add_derivative(int /*spin_index*/, const std::vector<Real>& /*derivative*/) override {
        throw std::logic_error(reason());
    }

    /// Nothing to rebuild.
    void
    orbitals_changed(const std::vector<std::vector<Real>>& /*orbital_density_by_spin*/) override {}

    /// Zero: there is no τ to be stationary or not, so convergence is the density's alone.
    [[nodiscard]] Real residual() const override {
        return 0.0;
    }

    /// Nothing to discard.
    void begin_evaluation() override {}

    /// Nothing to hand over: the solver keeps no kinetic-potential term.
    void hand_kinetic_potential_to(PlanewaveDiagonalizer& /*diagonalizer*/,
                                   int /*spin_index*/) const override {}

    /// Zero: there is no v_τ.
    [[nodiscard]] Real potential_energy() const override {
        return 0.0;
    }

    /// Nothing to record: both stay empty.
    void last_evaluation(std::vector<std::vector<Real>>& kinetic_energy_density_by_spin,
                         std::vector<std::vector<Real>>& derivative_by_spin) const override {
        kinetic_energy_density_by_spin.clear();
        derivative_by_spin.clear();
    }

    /// Another null source, which refuses to be read as this one does.
    [[nodiscard]] std::unique_ptr<ExchangeCorrelationEvaluationKineticEnergyDensity>
    detached() const override {
        return std::make_unique<NullPlanewaveKineticEnergyDensitySource>();
    }

    /// None: without v_τ the local V_xc(r) is the whole exchange-correlation operator.
    [[nodiscard]] std::optional<std::string> operator_beyond_local_potential() const override {
        return std::nullopt;
    }

  private:
    [[nodiscard]] static const char* reason() {
        return "An exchange-correlation functional read the kinetic energy density after "
               "declaring that it does not (reads_kinetic_energy_density() is false), so the "
               "run prepared none.";
    }
};

} // namespace q3
