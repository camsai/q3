#pragma once

/**
 * PlanewaveExchangeCorrelationEvaluation — ExchangeCorrelationEvaluation on a
 * plane-wave density grid.
 *
 * Built by PlanewaveEffectivePotentialCalculator for each potential it
 * assembles, around the density exchange-correlation acts on -- a
 * PlanewaveExchangeCorrelationDensity, valence plus any core charge -- and the
 * per-spin potential buffers it fills. The density object also carries the
 * valence density, because ∫ V_xc ρ_valence -- the term the total energy
 * subtracts from the band energy -- is accumulated here as the potential is.
 *
 * The kinetic energy density a functional reads is the orbitals' τ plus the
 * share the density object says the charge beyond the valence carries, and a
 * derivative with respect to τ goes both to the τ source and, through that
 * share, into the potential. Without a core charge the share is nothing.
 *
 * Everything a functional pushes is added, never assigned, and so is what
 * integrate_pointwise() produces: the buffers arrive zeroed and several
 * functionals may be evaluated into them in turn.
 *
 * The two pointwise routines are the ones PlanewaveEffectivePotentialCalculator
 * held before this class existed, loop for loop: which strategy evaluates the
 * kernel (local-density or gradient-corrected) is still decided by
 * create_exchange_correlation_potential_calculator(), and the energy integrals
 * are the same sums in the same order.
 */

#include <complex>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/density_gradient_operator.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_potential/factory.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_potential/init.hpp"
#include "layer_4_computation/effective_potential/planewave/result.hpp"

namespace q3 {

/// One evaluation of E_xc and V_xc on a plane-wave density grid.
class PlanewaveExchangeCorrelationEvaluation : public ExchangeCorrelationEvaluation {
  public:
    /**
     * `exchange_correlation_density` is the density the functional sees, with
     * the valence density beside it; `exchange_correlation_potential_by_spin`
     * holds one zeroed buffer of local_grid_points per spin channel;
     * `kinetic_energy_density` supplies τ and takes its derivative, or refuses
     * to. All are borrowed for the lifetime of this object.
     */
    PlanewaveExchangeCorrelationEvaluation(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        PlanewaveExchangeCorrelationDensity& exchange_correlation_density,
        std::vector<std::vector<Real>>& exchange_correlation_potential_by_spin,
        ExchangeCorrelationEvaluationKineticEnergyDensity& kinetic_energy_density)
        : planewave_basis_(planewave_basis)
        , crystal_structure_(crystal_structure)
        , exchange_correlation_density_(exchange_correlation_density)
        , exchange_correlation_potential_by_spin_(exchange_correlation_potential_by_spin)
        , kinetic_energy_density_(kinetic_energy_density)
        , density_gradient_operator_(planewave_basis, crystal_structure)
        , kinetic_energy_density_by_spin_(
              static_cast<std::size_t>(exchange_correlation_density.number_of_spin_components()))
        , whole_cell_grid_({planewave_basis.fft_rho().grid_dimension_1(),
                            planewave_basis.fft_rho().grid_dimension_2(),
                            planewave_basis.fft_rho().grid_dimension_3()},
                           crystal_structure)
        , atomic_positions_(crystal_structure.atomic_positions_bohr()) {}

    /// ∫ V_xc ρ_valence over the owned grid points, in Rydberg, for everything added so far.
    [[nodiscard]] Real exchange_correlation_potential_energy() const {
        return exchange_correlation_potential_energy_;
    }

    /// The number of spin channels the density was given in.
    [[nodiscard]] int number_of_spin_components() const override {
        return exchange_correlation_density_.number_of_spin_components();
    }

    /// One channel of the density exchange-correlation acts on (valence plus any core).
    [[nodiscard]] const std::vector<Real>& density(int spin_index) const override {
        return exchange_correlation_density_.density(spin_index);
    }

    /// ∇ρ of one channel, taken in reciprocal space the first time it is asked for.
    [[nodiscard]] const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int spin_index) override {
        return exchange_correlation_density_.density_gradient(spin_index);
    }

    /// τ of one channel for the density the functional sees: the orbitals' τ plus any core share.
    [[nodiscard]] const std::vector<Real>& kinetic_energy_density(int spin_index) override {
        std::vector<Real>& values = kinetic_energy_density_by_spin_[spin_index];
        if (values.empty()) {
            values = kinetic_energy_density_.values(spin_index);
            exchange_correlation_density_.add_kinetic_energy_density_share(spin_index, values);
        }
        return values;
    }

    /**
     * Hand ∂e/∂τ to the kinetic-energy-density object, which applies, keeps or
     * refuses it, and push what it implies through the density's share of τ.
     */
    void add_kinetic_energy_density_derivative(int spin_index,
                                               const std::vector<Real>& derivative) override {
        kinetic_energy_density_.add_derivative(spin_index, derivative);
        exchange_correlation_density_.push_kinetic_energy_density_share_derivative(
            spin_index, derivative, *this);
    }

    /// The atoms of the cell, Cartesian, in bohr.
    [[nodiscard]] const std::vector<Vector3D>& atomic_positions() const override {
        return atomic_positions_;
    }

    /// The density FFT grid and the cell; refused when this rank holds only part of the grid.
    [[nodiscard]] const ExchangeCorrelationEvaluationGrid& whole_cell_grid() const override {
        const FFTGrid& density_grid = planewave_basis_.fft_rho();
        if (density_grid.local_grid_points() != density_grid.total_grid_points()) {
            throw std::runtime_error(
                "This exchange-correlation functional reads the density over the whole cell, but "
                "the density grid is distributed over several MPI ranks here (this rank holds " +
                std::to_string(density_grid.local_grid_points()) + " of " +
                std::to_string(density_grid.total_grid_points()) +
                " points). Run it with one rank per k-point pool.");
        }
        return whole_cell_grid_;
    }

    /**
     * Evaluate `kernel` over this rank's grid points with the local-density or
     * gradient-corrected strategy it needs; adds its potential, returns its energy.
     */
    [[nodiscard]] Real integrate_pointwise(const PointwiseExchangeCorrelation& kernel) override {
        const int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        const int spin_components = number_of_spin_components();
        /**
         * Whether this kernel needs density gradients is decided here, by
         * create_exchange_correlation_potential_calculator(), and nowhere else.
         */
        const std::unique_ptr<ExchangeCorrelationPotentialCalculator> potential_calculator =
            create_exchange_correlation_potential_calculator(
                planewave_basis_, crystal_structure_, kernel);

        std::vector<std::vector<Real>> pointwise_potential_by_spin(
            spin_components, std::vector<Real>(local_grid_points));
        EffectivePotentialResult pointwise;
        if (spin_components == 1) {
            compute_exchange_correlation_potential_unpolarized(
                *potential_calculator, pointwise_potential_by_spin[0], pointwise);
        } else {
            compute_exchange_correlation_potential_spin_polarized(*potential_calculator,
                                                                  pointwise_potential_by_spin[0],
                                                                  pointwise_potential_by_spin[1],
                                                                  pointwise);
        }

        for (int spin_index = 0; spin_index < spin_components; ++spin_index) {
            std::vector<Real>& potential = exchange_correlation_potential_by_spin_[spin_index];
            for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
                potential[grid_index] += pointwise_potential_by_spin[spin_index][grid_index];
            }
        }
        exchange_correlation_potential_energy_ += pointwise.exchange_correlation_potential_energy;
        return pointwise.exchange_correlation_energy;
    }

    /// Add `derivative` to one channel's potential and its ∫ V ρ_valence to the running total.
    void add_density_derivative(int spin_index, const std::vector<Real>& derivative) override {
        const int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        if (static_cast<int>(derivative.size()) != local_grid_points) {
            throw std::invalid_argument(
                "An exchange-correlation density derivative must cover the owned grid points: "
                "expected " +
                std::to_string(local_grid_points) + " values, got " +
                std::to_string(derivative.size()));
        }
        std::vector<Real>& potential = exchange_correlation_potential_by_spin_[spin_index];
        const std::vector<Real>& valence_density =
            exchange_correlation_density_.valence_density(spin_index);
        Real potential_energy = 0.0;
        for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
            potential[grid_index] += derivative[grid_index];
            potential_energy += derivative[grid_index] * valence_density[grid_index];
        }
        exchange_correlation_potential_energy_ += potential_energy *
                                                  crystal_structure_.cell_volume() /
                                                  planewave_basis_.fft_rho().total_grid_points();
    }

    /// Add minus the divergence of `derivative`, taken in reciprocal space, to one channel.
    void add_density_gradient_derivative(
        int spin_index, const ExchangeCorrelationEvaluationVectorField& derivative) override {
        const int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        std::vector<Real> minus_divergence(static_cast<std::size_t>(local_grid_points), 0.0);
        density_gradient_operator_.subtract_gradient_divergence(
            derivative.x, derivative.y, derivative.z, minus_divergence);
        add_density_derivative(spin_index, minus_divergence);
    }

    /// Accumulate ∂E/∂R_a into position_derivative().
    void add_position_derivative(const std::vector<Vector3D>& derivative) override {
        if (derivative.size() != atomic_positions_.size()) {
            throw std::invalid_argument(
                "An exchange-correlation position derivative needs one entry per atom: expected " +
                std::to_string(atomic_positions_.size()) + ", got " +
                std::to_string(derivative.size()));
        }
        if (!position_derivative_) {
            position_derivative_.emplace(atomic_positions_.size(), Vector3D(0.0, 0.0, 0.0));
        }
        for (std::size_t atom = 0; atom < derivative.size(); ++atom) {
            (*position_derivative_)[atom] += derivative[atom];
        }
    }

    /**
     * ∂E/∂R_a pushed during the evaluation, Rydberg per bohr, one entry per
     * atom: by a functional organised around atoms, or by the core's τ handed
     * to a functional that reads τ. Absent when nothing pushed one, as for a
     * functional of the density alone.
     */
    [[nodiscard]] const std::optional<std::vector<Vector3D>>& position_derivative() const {
        return position_derivative_;
    }

  private:
    void compute_exchange_correlation_potential_unpolarized(
        const ExchangeCorrelationPotentialCalculator& exchange_correlation_potential_calculator,
        std::vector<Real>& exchange_correlation_potential,
        EffectivePotentialResult& output) const {
        int total_grid_points = planewave_basis_.fft_rho().total_grid_points();
        int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        Real cell_volume = crystal_structure_.cell_volume();
        const std::vector<Real>& exchange_correlation_density =
            exchange_correlation_density_.density(0);
        const std::vector<Real>& charge_density_real =
            exchange_correlation_density_.valence_density(0);

        exchange_correlation_potential.assign(local_grid_points, 0.0);
        std::vector<Real> exchange_correlation_energy_density(local_grid_points);

        exchange_correlation_potential_calculator.evaluate_unpolarized(
            exchange_correlation_density,
            exchange_correlation_density_.density_g(0),
            exchange_correlation_potential,
            exchange_correlation_energy_density);

        output.exchange_correlation_energy = 0.0;
        output.exchange_correlation_potential_energy = 0.0;
        for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
            output.exchange_correlation_energy += exchange_correlation_energy_density[grid_index] *
                                                  exchange_correlation_density[grid_index];
            output.exchange_correlation_potential_energy +=
                exchange_correlation_potential[grid_index] * charge_density_real[grid_index];
        }
        output.exchange_correlation_energy *= cell_volume / total_grid_points;
        output.exchange_correlation_potential_energy *= cell_volume / total_grid_points;
    }

    void compute_exchange_correlation_potential_spin_polarized(
        const ExchangeCorrelationPotentialCalculator& exchange_correlation_potential_calculator,
        std::vector<Real>& exchange_correlation_potential_up,
        std::vector<Real>& exchange_correlation_potential_down,
        EffectivePotentialResult& output) const {
        int total_grid_points = planewave_basis_.fft_rho().total_grid_points();
        int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        Real cell_volume = crystal_structure_.cell_volume();
        const std::vector<Real>& exchange_correlation_density_up =
            exchange_correlation_density_.density(0);
        const std::vector<Real>& exchange_correlation_density_down =
            exchange_correlation_density_.density(1);
        const std::vector<Real>& charge_density_up =
            exchange_correlation_density_.valence_density(0);
        const std::vector<Real>& charge_density_down =
            exchange_correlation_density_.valence_density(1);

        exchange_correlation_potential_up.assign(local_grid_points, 0.0);
        exchange_correlation_potential_down.assign(local_grid_points, 0.0);
        std::vector<Real> exchange_correlation_energy_density(local_grid_points);

        exchange_correlation_potential_calculator.evaluate_spin_polarized(
            exchange_correlation_density_up,
            exchange_correlation_density_down,
            exchange_correlation_density_.density_g(0),
            exchange_correlation_density_.density_g(1),
            exchange_correlation_potential_up,
            exchange_correlation_potential_down,
            exchange_correlation_energy_density);

        output.exchange_correlation_energy = 0.0;
        output.exchange_correlation_potential_energy = 0.0;
        for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
            Real total_density = exchange_correlation_density_up[grid_index] +
                                 exchange_correlation_density_down[grid_index];
            output.exchange_correlation_energy +=
                exchange_correlation_energy_density[grid_index] * total_density;
            output.exchange_correlation_potential_energy +=
                exchange_correlation_potential_up[grid_index] * charge_density_up[grid_index] +
                exchange_correlation_potential_down[grid_index] * charge_density_down[grid_index];
        }
        output.exchange_correlation_energy *= cell_volume / total_grid_points;
        output.exchange_correlation_potential_energy *= cell_volume / total_grid_points;
    }

    const PlanewaveBasis& planewave_basis_;
    const Crystal& crystal_structure_;
    PlanewaveExchangeCorrelationDensity& exchange_correlation_density_;
    std::vector<std::vector<Real>>& exchange_correlation_potential_by_spin_;
    ExchangeCorrelationEvaluationKineticEnergyDensity& kinetic_energy_density_;
    PlanewaveDensityGradientOperator density_gradient_operator_;
    /// τ per channel as the functional reads it; empty until first asked for.
    std::vector<std::vector<Real>> kinetic_energy_density_by_spin_;
    ExchangeCorrelationEvaluationGrid whole_cell_grid_;
    std::vector<Vector3D> atomic_positions_;
    std::optional<std::vector<Vector3D>> position_derivative_;
    Real exchange_correlation_potential_energy_{0.0};
};

} // namespace q3
