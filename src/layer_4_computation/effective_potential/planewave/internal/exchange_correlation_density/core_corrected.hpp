#pragma once

/**
 * CoreCorrectedPlanewaveExchangeCorrelationDensity — the valence density plus
 * the core charge of a nonlinear core correction, as exchange-correlation sees
 * it.
 *
 * The core charge is split equally between the spin channels, and added to the
 * valence density in both forms: on the grid points, and in reciprocal space,
 * where the valence density's transform gains the core charge's own
 * coefficients (so the core charge is never transformed again).
 *
 * The kinetic energy density belongs to the density it is read with. The
 * orbitals give τ of the valence density; the core charge has no orbitals, and
 * adding it to ρ alone would leave τ below the von Weizsäcker bound
 * W[ρ] = |∇ρ|²/(8ρ) that every density's τ obeys, which no functional of τ is
 * built for. So the core charge is given the least τ it can have:
 *
 *     τ = τ_valence + W[ρ_valence + ρ_core] − W[ρ_valence] ,
 *
 * which leaves τ − W, the part a meta-GGA measures, exactly the valence
 * orbitals' own. The added term depends on the valence density, and a
 * derivative with respect to τ goes through it into the potential: with
 * ∂W/∂ρ = −|∇ρ|²/(8ρ²) and ∂W/∂∇ρ = ∇ρ/(4ρ), taken at the density seen minus
 * the same at the valence density.
 */

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include "layer_0_core/math/tolerances.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/density_gradient_operator.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"

namespace q3 {

/// The valence density plus a nonlinear core correction's core charge.
class CoreCorrectedPlanewaveExchangeCorrelationDensity
    : public PlanewaveExchangeCorrelationDensity {
  public:
    /**
     * `charge_density_real` is the valence density, `number_of_spin_components`
     * channels on the owned grid points, borrowed for the lifetime of this
     * object. `core_charge_density_g` is the core charge by global G-vector
     * index and `core_charge_density_real` the same charge on the owned grid
     * points.
     */
    CoreCorrectedPlanewaveExchangeCorrelationDensity(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        const std::vector<std::vector<Real>>& charge_density_real,
        int number_of_spin_components,
        const std::vector<Complex>& core_charge_density_g,
        const std::vector<Real>& core_charge_density_real)
        : valence_(
              planewave_basis, crystal_structure, charge_density_real, number_of_spin_components)
        , density_(static_cast<std::size_t>(number_of_spin_components))
        , density_g_(static_cast<std::size_t>(number_of_spin_components))
        , density_gradient_operator_(planewave_basis, crystal_structure)
        , density_gradient_by_spin_(static_cast<std::size_t>(number_of_spin_components)) {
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

    /// Add W[ρ_valence + ρ_core] − W[ρ_valence], the core charge's least τ.
    void add_kinetic_energy_density_share(int spin_index,
                                          std::vector<Real>& kinetic_energy_density) override {
        const std::vector<Real>& seen = density_[spin_index];
        const std::vector<Real>& valence = valence_.density(spin_index);
        const ExchangeCorrelationEvaluationVectorField& seen_gradient =
            density_gradient(spin_index);
        const ExchangeCorrelationEvaluationVectorField& valence_gradient =
            valence_.density_gradient(spin_index);
        for (std::size_t point = 0; point < kinetic_energy_density.size(); ++point) {
            kinetic_energy_density[point] +=
                PlanewaveVonWeizsaeckerKineticEnergyDensity::value(
                    seen[point], gradient_squared(seen_gradient, point)) -
                PlanewaveVonWeizsaeckerKineticEnergyDensity::value(
                    valence[point], gradient_squared(valence_gradient, point));
        }
    }

    /**
     * Push d·(∂W/∂ρ at the density seen − at the valence density) as a density
     * derivative and d·(∂W/∂∇ρ, likewise) as a gradient derivative.
     */
    void push_kinetic_energy_density_share_derivative(
        int spin_index,
        const std::vector<Real>& derivative,
        ExchangeCorrelationEvaluation& evaluation) override {
        const std::vector<Real>& seen = density_[spin_index];
        const std::vector<Real>& valence = valence_.density(spin_index);
        const ExchangeCorrelationEvaluationVectorField& seen_gradient =
            density_gradient(spin_index);
        const ExchangeCorrelationEvaluationVectorField& valence_gradient =
            valence_.density_gradient(spin_index);
        const std::size_t points = derivative.size();
        std::vector<Real> density_derivative(points);
        ExchangeCorrelationEvaluationVectorField gradient_derivative;
        gradient_derivative.x.resize(points);
        gradient_derivative.y.resize(points);
        gradient_derivative.z.resize(points);
        for (std::size_t point = 0; point < points; ++point) {
            const Real seen_slope = PlanewaveVonWeizsaeckerKineticEnergyDensity::density_derivative(
                seen[point], gradient_squared(seen_gradient, point));
            const Real valence_slope =
                PlanewaveVonWeizsaeckerKineticEnergyDensity::density_derivative(
                    valence[point], gradient_squared(valence_gradient, point));
            const Real seen_factor =
                PlanewaveVonWeizsaeckerKineticEnergyDensity::gradient_derivative_factor(
                    seen[point]);
            const Real valence_factor =
                PlanewaveVonWeizsaeckerKineticEnergyDensity::gradient_derivative_factor(
                    valence[point]);
            density_derivative[point] = derivative[point] * (seen_slope - valence_slope);
            gradient_derivative.x[point] =
                derivative[point] *
                (seen_gradient.x[point] * seen_factor - valence_gradient.x[point] * valence_factor);
            gradient_derivative.y[point] =
                derivative[point] *
                (seen_gradient.y[point] * seen_factor - valence_gradient.y[point] * valence_factor);
            gradient_derivative.z[point] =
                derivative[point] *
                (seen_gradient.z[point] * seen_factor - valence_gradient.z[point] * valence_factor);
        }
        evaluation.add_density_derivative(spin_index, density_derivative);
        evaluation.add_density_gradient_derivative(spin_index, gradient_derivative);
    }

  private:
    /// |∇ρ|² at one grid point.
    [[nodiscard]] static Real
    gradient_squared(const ExchangeCorrelationEvaluationVectorField& gradient, std::size_t point) {
        return gradient.x[point] * gradient.x[point] + gradient.y[point] * gradient.y[point] +
               gradient.z[point] * gradient.z[point];
    }

    /// The valence density on its own, with its reciprocal-space form and gradient.
    ValencePlanewaveExchangeCorrelationDensity valence_;
    std::vector<std::vector<Real>> density_;
    std::vector<std::vector<Complex>> density_g_;
    PlanewaveDensityGradientOperator density_gradient_operator_;
    /// ∇ρ of the density seen, per spin channel, filled the first time it is asked for.
    std::vector<ExchangeCorrelationEvaluationVectorField> density_gradient_by_spin_;
};

} // namespace q3
