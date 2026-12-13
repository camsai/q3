#pragma once

/**
 * ValencePlanewaveExchangeCorrelationDensity — the valence density as
 * exchange-correlation sees it, when no pseudopotential carries a core charge.
 *
 * The density a functional reads is then the valence density itself, so it is
 * borrowed rather than copied, and it carries no τ beyond the orbitals' own:
 * the τ share it adds and the derivative it pushes are both nothing, at no
 * cost.
 */

#include <complex>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/density_gradient_operator.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"

namespace q3 {

/// The valence density, read by exchange-correlation as it is.
class ValencePlanewaveExchangeCorrelationDensity : public PlanewaveExchangeCorrelationDensity {
  public:
    /**
     * `charge_density_real` holds `number_of_spin_components` channels on the
     * owned grid points and is borrowed for the lifetime of this object; its
     * reciprocal-space form is taken here.
     */
    ValencePlanewaveExchangeCorrelationDensity(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        const std::vector<std::vector<Real>>& charge_density_real,
        int number_of_spin_components)
        : charge_density_real_(charge_density_real)
        , number_of_spin_components_(number_of_spin_components)
        , density_g_(static_cast<std::size_t>(number_of_spin_components))
        , density_gradient_operator_(planewave_basis, crystal_structure)
        , density_gradient_by_spin_(static_cast<std::size_t>(number_of_spin_components)) {
        for (int spin_index = 0; spin_index < number_of_spin_components; ++spin_index) {
            planewave_basis.rho_r_to_compact_g(charge_density_real[spin_index],
                                               density_g_[spin_index]);
        }
    }

    /// The number of channels the valence density was given in.
    [[nodiscard]] int number_of_spin_components() const override {
        return number_of_spin_components_;
    }

    /// The valence density.
    [[nodiscard]] const std::vector<Real>& density(int spin_index) const override {
        return charge_density_real_[spin_index];
    }

    /// The valence density's compact reciprocal-space form, taken at construction.
    [[nodiscard]] const std::vector<Complex>& density_g(int spin_index) const override {
        return density_g_[spin_index];
    }

    /// The same as density().
    [[nodiscard]] const std::vector<Real>& valence_density(int spin_index) const override {
        return charge_density_real_[spin_index];
    }

    /// ∇ρ of one valence channel, taken the first time it is asked for.
    [[nodiscard]] const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int spin_index) override {
        ExchangeCorrelationEvaluationVectorField& gradient = density_gradient_by_spin_[spin_index];
        if (gradient.x.empty()) {
            density_gradient_operator_.compute_density_gradient(
                density_g_[spin_index], gradient.x, gradient.y, gradient.z);
        }
        return gradient;
    }

    /// Nothing: the valence τ is the whole τ of the valence density.
    void add_kinetic_energy_density_share(int /*spin_index*/,
                                          std::vector<Real>& /*kinetic_energy_density*/) override {}

    /// Nothing: there is no share of τ for ∂e/∂τ to act through.
    void push_kinetic_energy_density_share_derivative(
        int /*spin_index*/,
        const std::vector<Real>& /*derivative*/,
        ExchangeCorrelationEvaluation& /*evaluation*/) override {}

    /// V_xc itself: with no share of τ, any added charge feels what the valence density does.
    [[nodiscard]] std::vector<Complex> core_charge_potential_g(
        const std::vector<Complex>& exchange_correlation_potential_g) const override {
        return exchange_correlation_potential_g;
    }

  private:
    const std::vector<std::vector<Real>>& charge_density_real_;
    int number_of_spin_components_;
    std::vector<std::vector<Complex>> density_g_;
    PlanewaveDensityGradientOperator density_gradient_operator_;
    /// ∇ρ per spin channel, filled the first time it is asked for.
    std::vector<ExchangeCorrelationEvaluationVectorField> density_gradient_by_spin_;
};

} // namespace q3
