#pragma once

/**
 * VonWeizsaeckerPlanewaveCoreKineticEnergyDensity — the τ of a core charge
 * that comes with none: the least a density can have.
 *
 * The kinetic energy density belongs to the density it is read with. The
 * orbitals give τ of the valence density; a norm-conserving or ultrasoft
 * dataset's core correction has no orbitals, and adding it to ρ alone would
 * leave τ below the von Weizsäcker bound W[ρ] = |∇ρ|²/(8ρ) that every
 * density's τ obeys, which no functional of τ is built for. So the core charge
 * is given the least τ it can have:
 *
 *     τ = τ_valence + W[ρ_valence + ρ_core] − W[ρ_valence] ,
 *
 * which leaves τ − W, the part a meta-GGA measures, exactly the valence
 * orbitals' own. The added term depends on the valence density, and a
 * derivative with respect to τ goes through it into the potential: with
 * ∂W/∂ρ = −|∇ρ|²/(8ρ²) and ∂W/∂∇ρ = ∇ρ/(4ρ), taken at the density seen minus
 * the same at the valence density.
 *
 * The two halves of that difference are not felt alike. W[ρ_valence + ρ_core]
 * depends on the valence density and on the core charge in the same way, so
 * its slopes belong to ∂E/∂ρ_valence and to ∂E/∂ρ_core both, and are pushed.
 * −W[ρ_valence] depends on the valence density alone: its slopes are part of
 * V_xc, which the orbitals feel, and no part of what a core charge moved at a
 * fixed valence density feels. So that half is handed back apart
 * (PlanewaveValenceOnlyDensityDerivative), and the density takes it out of
 * V_xc again for the core charge. Contracting the core charge with V_xc
 * itself, as the force and stress of the core correction once did, adds
 * ∫ v_τ · δW/δρ[ρ_valence] · ∂ρ_core/∂R to them, a term that is not in the
 * energy.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"

namespace q3 {

/// W[ρ_valence + ρ_core] − W[ρ_valence], channel by channel.
class VonWeizsaeckerPlanewaveCoreKineticEnergyDensity : public PlanewaveCoreKineticEnergyDensity {
  public:
    /// Add W[ρ_valence + ρ_core] − W[ρ_valence], the core charge's least τ.
    void add_share(int spin_index,
                   PlanewaveExchangeCorrelationDensity& seen,
                   PlanewaveExchangeCorrelationDensity& valence,
                   std::vector<Real>& kinetic_energy_density) const override {
        const std::vector<Real>& seen_density = seen.density(spin_index);
        const std::vector<Real>& valence_density = valence.density(spin_index);
        const ExchangeCorrelationEvaluationVectorField& seen_gradient =
            seen.density_gradient(spin_index);
        const ExchangeCorrelationEvaluationVectorField& valence_gradient =
            valence.density_gradient(spin_index);
        for (std::size_t point = 0; point < kinetic_energy_density.size(); ++point) {
            kinetic_energy_density[point] +=
                PlanewaveVonWeizsaeckerKineticEnergyDensity::value(
                    seen_density[point], gradient_squared(seen_gradient, point)) -
                PlanewaveVonWeizsaeckerKineticEnergyDensity::value(
                    valence_density[point], gradient_squared(valence_gradient, point));
        }
    }

    /**
     * What d = `derivative` implies through W[ρ_valence + ρ_core] − W[ρ_valence],
     * in two parts. The slopes at the density seen, d·∂W/∂ρ as a density
     * derivative and d·∂W/∂∇ρ as a gradient derivative, are felt by the valence
     * density and the core charge alike, and are pushed. Minus the same at the
     * valence density is felt by the valence density only, and is returned.
     */
    [[nodiscard]] PlanewaveValenceOnlyDensityDerivative
    push_share_derivative(int spin_index,
                          PlanewaveExchangeCorrelationDensity& seen,
                          PlanewaveExchangeCorrelationDensity& valence,
                          const std::vector<Real>& derivative,
                          ExchangeCorrelationEvaluation& evaluation) const override {
        const std::vector<Real>& seen_density = seen.density(spin_index);
        const std::vector<Real>& valence_density = valence.density(spin_index);
        const ExchangeCorrelationEvaluationVectorField& seen_gradient =
            seen.density_gradient(spin_index);
        const ExchangeCorrelationEvaluationVectorField& valence_gradient =
            valence.density_gradient(spin_index);
        const std::size_t points = derivative.size();
        std::vector<Real> seen_density_derivative(points);
        ExchangeCorrelationEvaluationVectorField seen_gradient_derivative;
        PlanewaveValenceOnlyDensityDerivative valence_only;
        valence_only.density_derivative.resize(points);
        for (ExchangeCorrelationEvaluationVectorField* field :
             {&seen_gradient_derivative, &valence_only.gradient_derivative}) {
            field->x.resize(points);
            field->y.resize(points);
            field->z.resize(points);
        }
        for (std::size_t point = 0; point < points; ++point) {
            const Real seen_slope = PlanewaveVonWeizsaeckerKineticEnergyDensity::density_derivative(
                seen_density[point], gradient_squared(seen_gradient, point));
            const Real valence_slope =
                PlanewaveVonWeizsaeckerKineticEnergyDensity::density_derivative(
                    valence_density[point], gradient_squared(valence_gradient, point));
            const Real seen_factor =
                derivative[point] *
                PlanewaveVonWeizsaeckerKineticEnergyDensity::gradient_derivative_factor(
                    seen_density[point]);
            const Real valence_factor =
                -derivative[point] *
                PlanewaveVonWeizsaeckerKineticEnergyDensity::gradient_derivative_factor(
                    valence_density[point]);
            seen_density_derivative[point] = derivative[point] * seen_slope;
            valence_only.density_derivative[point] = -derivative[point] * valence_slope;
            seen_gradient_derivative.x[point] = seen_gradient.x[point] * seen_factor;
            seen_gradient_derivative.y[point] = seen_gradient.y[point] * seen_factor;
            seen_gradient_derivative.z[point] = seen_gradient.z[point] * seen_factor;
            valence_only.gradient_derivative.x[point] = valence_gradient.x[point] * valence_factor;
            valence_only.gradient_derivative.y[point] = valence_gradient.y[point] * valence_factor;
            valence_only.gradient_derivative.z[point] = valence_gradient.z[point] * valence_factor;
        }
        evaluation.add_density_derivative(spin_index, seen_density_derivative);
        evaluation.add_density_gradient_derivative(spin_index, seen_gradient_derivative);
        return valence_only;
    }

  private:
    /// |∇ρ|² at one grid point.
    [[nodiscard]] static Real
    gradient_squared(const ExchangeCorrelationEvaluationVectorField& gradient, std::size_t point) {
        return gradient.x[point] * gradient.x[point] + gradient.y[point] * gradient.y[point] +
               gradient.z[point] * gradient.z[point];
    }
};

} // namespace q3
