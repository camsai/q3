#pragma once

/**
 * CoreCorrectedPlanewaveExchangeCorrelationDensity — the valence density plus
 * the datasets' core charge (a norm-conserving or ultrasoft dataset's nonlinear
 * core correction, a PAW dataset's pseudized core ñ_c), as exchange-correlation
 * sees it.
 *
 * The core charge is split equally between the spin channels, and added to the
 * valence density in both forms: on the grid points, and in reciprocal space,
 * where the valence density's transform gains the core charge's own
 * coefficients (so the core charge is never transformed again).
 *
 * The kinetic energy density belongs to the density it is read with: a
 * functional that reads τ reads the core charge's τ with it. Where that τ comes
 * from depends on the datasets (the least a density can have, for a charge
 * that comes with none; the datasets' own, for PAW), so it is the
 * PlanewaveCoreKineticEnergyDensity this density is given that adds each
 * channel's share and takes the derivative with respect to τ back.
 *
 * A share of τ may depend on the valence density in a way the core charge
 * does not repeat. What a derivative with respect to τ implies through that
 * dependence is felt by the valence density only: the core τ hands it back
 * apart (PlanewaveValenceOnlyDensityDerivative), and this density folds it into
 * the potential, its divergence taken here, and keeps it, so that
 * core_charge_potential_g() can take it out of V_xc again for the force and
 * stress of the core correction.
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
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"

namespace q3 {

/// The valence density plus a dataset's core charge, with the τ that charge carries.
class CoreCorrectedPlanewaveExchangeCorrelationDensity
    : public PlanewaveExchangeCorrelationDensity {
  public:
    /**
     * `charge_density_real` is the valence density, `number_of_spin_components`
     * channels on the owned grid points, borrowed for the lifetime of this
     * object. `core_charge_density_g` is the core charge by global G-vector
     * index and `core_charge_density_real` the same charge on the owned grid
     * points. `core_kinetic_energy_density` is the τ that charge carries,
     * borrowed for the lifetime of this object.
     */
    CoreCorrectedPlanewaveExchangeCorrelationDensity(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        const std::vector<std::vector<Real>>& charge_density_real,
        int number_of_spin_components,
        const std::vector<Complex>& core_charge_density_g,
        const std::vector<Real>& core_charge_density_real,
        const PlanewaveCoreKineticEnergyDensity& core_kinetic_energy_density)
        : planewave_basis_(planewave_basis)
        , valence_(
              planewave_basis, crystal_structure, charge_density_real, number_of_spin_components)
        , density_(static_cast<std::size_t>(number_of_spin_components))
        , density_g_(static_cast<std::size_t>(number_of_spin_components))
        , density_gradient_operator_(planewave_basis, crystal_structure)
        , density_gradient_by_spin_(static_cast<std::size_t>(number_of_spin_components))
        , core_kinetic_energy_density_(core_kinetic_energy_density) {
        const int local_grid_points = planewave_basis.fft_rho().local_grid_points();
        const LocalDensityGLayout& layout = planewave_basis.local_density_g_layout();
        for (int spin_index = 0; spin_index < number_of_spin_components; ++spin_index) {
            const std::vector<Real>& valence = charge_density_real[spin_index];
            std::vector<Real>& density = density_[spin_index];
            density.resize(static_cast<std::size_t>(local_grid_points));
            for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
                density[grid_index] = valence[grid_index];
                density[grid_index] +=
                    core_charge_density_real[grid_index] / number_of_spin_components;
            }

            std::vector<Complex>& density_g = density_g_[spin_index];
            density_g = valence_.density_g(spin_index);
            for (int entry = 0; entry < layout.size(); ++entry) {
                const int g_vector_index = layout.global_g_indices()[entry];
                if (g_vector_index < static_cast<int>(core_charge_density_g.size())) {
                    density_g[entry] += core_charge_density_g[g_vector_index] /
                                        static_cast<Real>(number_of_spin_components);
                }
            }
        }
    }

    /// The number of channels the valence density was given in.
    [[nodiscard]] int number_of_spin_components() const override {
        return valence_.number_of_spin_components();
    }

    /// The valence density plus this channel's half (or all) of the core charge.
    [[nodiscard]] const std::vector<Real>& density(int spin_index) const override {
        return density_[spin_index];
    }

    /// The valence density's compact reciprocal-space form plus the core charge's coefficients.
    [[nodiscard]] const std::vector<Complex>& density_g(int spin_index) const override {
        return density_g_[spin_index];
    }

    /// The valence density alone, as it was given.
    [[nodiscard]] const std::vector<Real>& valence_density(int spin_index) const override {
        return valence_.density(spin_index);
    }

    /// ∇ρ of one channel of the density seen, taken the first time it is asked for.
    [[nodiscard]] const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int spin_index) override {
        ExchangeCorrelationEvaluationVectorField& gradient = density_gradient_by_spin_[spin_index];
        if (gradient.x.empty()) {
            density_gradient_operator_.compute_density_gradient(
                density_g_[spin_index], gradient.x, gradient.y, gradient.z);
        }
        return gradient;
    }

    /// Add this channel's share of the core charge's τ, as the core's τ says.
    void add_kinetic_energy_density_share(int spin_index,
                                          std::vector<Real>& kinetic_energy_density) override {
        core_kinetic_energy_density_.add_share(spin_index, *this, valence_, kinetic_energy_density);
    }

    /**
     * Push what a derivative with respect to τ implies through the core's τ, as
     * it says. The part it hands back for the valence density alone is pushed
     * as one density derivative, its divergence taken here, and kept, averaged
     * over spin, for core_charge_potential_g() to take out again.
     */
    void push_kinetic_energy_density_share_derivative(
        int spin_index,
        const std::vector<Real>& derivative,
        ExchangeCorrelationEvaluation& evaluation) override {
        PlanewaveValenceOnlyDensityDerivative valence_only =
            core_kinetic_energy_density_.push_share_derivative(
                spin_index, *this, valence_, derivative, evaluation);
        if (valence_only.empty()) {
            return;
        }
        std::vector<Real>& valence_only_potential = valence_only.density_derivative;
        density_gradient_operator_.subtract_gradient_divergence(valence_only.gradient_derivative.x,
                                                                valence_only.gradient_derivative.y,
                                                                valence_only.gradient_derivative.z,
                                                                valence_only_potential);
        evaluation.add_density_derivative(spin_index, valence_only_potential);
        if (valence_only_potential_.empty()) {
            valence_only_potential_.assign(valence_only_potential.size(), 0.0);
        }
        const Real spin_average_weight = 1.0 / static_cast<Real>(number_of_spin_components());
        for (std::size_t point = 0; point < valence_only_potential.size(); ++point) {
            valence_only_potential_[point] += spin_average_weight * valence_only_potential[point];
        }
    }

    /**
     * V_xc less the part only the valence density feels: the transform of the
     * spin-averaged valence-only potential pushed so far. Nothing was pushed
     * for a functional that does not read τ, or by a core τ that does not
     * depend on the valence density, and V_xc is returned as it is, without a
     * transform.
     */
    [[nodiscard]] std::vector<Complex> core_charge_potential_g(
        const std::vector<Complex>& exchange_correlation_potential_g) const override {
        std::vector<Complex> core_charge_potential_g = exchange_correlation_potential_g;
        if (valence_only_potential_.empty()) {
            return core_charge_potential_g;
        }
        std::vector<Complex> valence_only_potential_g;
        planewave_basis_.rho_r_to_g(valence_only_potential_, valence_only_potential_g);
        for (std::size_t g_vector_index = 0; g_vector_index < core_charge_potential_g.size();
             ++g_vector_index) {
            core_charge_potential_g[g_vector_index] -= valence_only_potential_g[g_vector_index];
        }
        return core_charge_potential_g;
    }

  private:
    const PlanewaveBasis& planewave_basis_;
    /// The valence density on its own, with its reciprocal-space form and gradient.
    ValencePlanewaveExchangeCorrelationDensity valence_;
    std::vector<std::vector<Real>> density_;
    std::vector<std::vector<Complex>> density_g_;
    PlanewaveDensityGradientOperator density_gradient_operator_;
    /// ∇ρ of the density seen, per spin channel, filled the first time it is asked for.
    std::vector<ExchangeCorrelationEvaluationVectorField> density_gradient_by_spin_;
    const PlanewaveCoreKineticEnergyDensity& core_kinetic_energy_density_;
    /**
     * The part of V_xc only the valence density feels, averaged over spin, on
     * the owned grid points; empty until a core τ hands one back.
     */
    std::vector<Real> valence_only_potential_;
};

} // namespace q3
