#pragma once

/**
 * PlanewaveEffectivePotentialCalculator — Hartree + exchange-correlation + ionic local
 * potential assembly for a plane-wave Kohn-Sham representation.
 *
 * Given the spin-resolved charge density and the ionic local potential, this
 * calculator produces the real-space effective potential per spin and its
 * reciprocal-space projections, together with the Hartree and exchange-correlation
 * energy terms. It holds no mutable state; the SCF iterator owns the result and
 * copies it into its own members/energies.
 *
 * The density exchange-correlation acts on is built by the virtual method
 * build_exchange_correlation_density(): the valence density here, and in the
 * pseudopotential subclass (PseudopotentialPlanewaveEffectivePotentialCalculator,
 * which every kind of dataset runs with) the valence density plus the core
 * charge the datasets carry (see create_planewave_exchange_correlation_density()).
 */

#include <cmath>
#include <complex>
#include <memory>
#include <optional>
#include <vector>

#include "layer_0_core/profiling/stage_timer.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/valence.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/planewave/result.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/init.hpp"

namespace q3 {

class PlanewaveEffectivePotentialCalculator {
  public:
    PlanewaveEffectivePotentialCalculator(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        const XCFunctional& exchange_correlation,
        const execution::PlanewaveExecutionPolicy& execution_policy)
        : planewave_basis_(planewave_basis)
        , crystal_structure_(crystal_structure)
        , exchange_correlation_(exchange_correlation)
        , execution_policy_(execution_policy) {}

    virtual ~PlanewaveEffectivePotentialCalculator() = default;

    /**
     * `kinetic_energy_density` supplies τ to a functional that reads it and takes
     * the ∂e/∂τ it returns, or refuses both; what the caller passes decides.
     */
    EffectivePotentialResult
    compute(const std::vector<std::vector<Real>>& charge_density_real,
            int number_of_spin_components,
            const std::vector<Complex>& local_ionic_potential_g,
            ExchangeCorrelationEvaluationKineticEnergyDensity& kinetic_energy_density) const {
        EffectivePotentialResult output;
        StageTimer stage_timer("potential.total");
        int local_grid_points = planewave_basis_.fft_rho().local_grid_points();

        std::vector<Real> total_charge_density_real(local_grid_points, 0.0);
        for (int spin_index = 0; spin_index < number_of_spin_components; ++spin_index) {
            for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
                total_charge_density_real[grid_index] +=
                    charge_density_real[spin_index][grid_index];
            }
        }
        planewave_basis_.rho_r_to_g(total_charge_density_real, output.charge_density_g);

        std::vector<Real> hartree_potential_real;
        std::vector<Complex> hartree_potential_g;
        {
            StageTimer hartree_timer("potential.hartree");
            hartree_potential_real = compute_hartree_potential(output, hartree_potential_g);
        }

        std::optional<StageTimer> density_timer(std::in_place,
                                                "potential.exchange_correlation_density");
        const std::unique_ptr<PlanewaveExchangeCorrelationDensity> exchange_correlation_density =
            build_exchange_correlation_density(charge_density_real, number_of_spin_components);

        density_timer.reset();
        std::optional<StageTimer> evaluation_timer(std::in_place, "potential.exchange_correlation");
        /**
         * The functional evaluates itself: it pulls the fields it depends on from the
         * evaluation and pushes its derivatives back, or -- a point-by-point one --
         * hands the evaluation its kernel. Nothing here asks which kind it is.
         */
        std::vector<std::vector<Real>> exchange_correlation_potential_by_spin(
            number_of_spin_components, std::vector<Real>(local_grid_points, 0.0));
        PlanewaveExchangeCorrelationEvaluation exchange_correlation_evaluation(
            planewave_basis_,
            crystal_structure_,
            *exchange_correlation_density,
            exchange_correlation_potential_by_spin,
            kinetic_energy_density);
        output.exchange_correlation_energy =
            exchange_correlation_.evaluate(exchange_correlation_evaluation);
        output.exchange_correlation_potential_energy =
            exchange_correlation_evaluation.exchange_correlation_potential_energy();
        output.exchange_correlation_position_derivative =
            exchange_correlation_evaluation.position_derivative();

        /**
         * Reduce XC energy and XC potential energy within this pool.
         * Both are real-space slab integrals (over local_grid_points) and each rank
         * in the band communicator holds only its slab of the grid. With 1-rank-per-pool
         * this is a no-op; with multiple ranks per pool the partial sums must be combined.
         */
        execution_policy_.reduce_within_pool_scalar(output.exchange_correlation_energy);
        execution_policy_.reduce_within_pool_scalar(output.exchange_correlation_potential_energy);
        evaluation_timer.reset();

        StageTimer assemble_timer("potential.assemble");
        assemble_effective_potential(hartree_potential_real,
                                     hartree_potential_g,
                                     exchange_correlation_potential_by_spin,
                                     number_of_spin_components,
                                     local_ionic_potential_g,
                                     output);
        output.core_charge_exchange_correlation_potential_g =
            exchange_correlation_density->core_charge_potential_g(
                output.exchange_correlation_potential_g);
        return output;
    }

    /**
     * The exchange-correlation energy of `functional` on this density, in
     * Rydberg, evaluated once and not fed back into the potential.
     *
     * For evaluating one functional on the density and orbitals another
     * functional converged, without a self-consistent cycle of its own. The
     * density it sees is built exactly as in compute(), core charge included;
     * `kinetic_energy_density` supplies τ and receives whatever ∂e/∂τ the
     * functional returns. The potential the functional pushes is discarded.
     *
     * The core charge carries the τ this calculator was built with, which
     * follows the run's own functional: a calculator with a core charge, built
     * for a functional that does not read τ, refuses one that does here
     * (NullPlanewaveCoreKineticEnergyDensity), and a functional of τ is
     * evaluated on a calculator built for one.
     */
    [[nodiscard]] Real evaluate_exchange_correlation_energy(
        const XCFunctional& functional,
        const std::vector<std::vector<Real>>& charge_density_real,
        int number_of_spin_components,
        ExchangeCorrelationEvaluationKineticEnergyDensity& kinetic_energy_density) const {
        int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        const std::unique_ptr<PlanewaveExchangeCorrelationDensity> exchange_correlation_density =
            build_exchange_correlation_density(charge_density_real, number_of_spin_components);
        std::vector<std::vector<Real>> discarded_potential_by_spin(
            number_of_spin_components, std::vector<Real>(local_grid_points, 0.0));
        PlanewaveExchangeCorrelationEvaluation evaluation(planewave_basis_,
                                                          crystal_structure_,
                                                          *exchange_correlation_density,
                                                          discarded_potential_by_spin,
                                                          kinetic_energy_density);
        Real energy = functional.evaluate(evaluation);
        execution_policy_.reduce_within_pool_scalar(energy);
        return energy;
    }

  protected:
    const PlanewaveBasis& planewave_basis_;
    const Crystal& crystal_structure_;
    const XCFunctional& exchange_correlation_;
    const execution::PlanewaveExecutionPolicy& execution_policy_;
    mutable std::vector<Real> cached_local_ionic_potential_real_;

    /**
     * The density the exchange-correlation functional sees, borrowing
     * `charge_density_real`: here the valence density itself. A subclass
     * overrides it to add what its pseudopotentials contribute (a core charge).
     *
     * The reciprocal-space density is compact: this rank's G-vectors, in the basis'
     * local_density_g_layout(). Its only consumer, the gradient of a GGA, multiplies by iG
     * and transforms straight back, which needs nothing more -- so completing it across
     * the pool, an all-reduce of every G-vector, was a cost with no reader.
     */
    [[nodiscard]] virtual std::unique_ptr<PlanewaveExchangeCorrelationDensity>
    build_exchange_correlation_density(const std::vector<std::vector<Real>>& charge_density_real,
                                       int number_of_spin_components) const {
        return std::make_unique<ValencePlanewaveExchangeCorrelationDensity>(
            planewave_basis_, crystal_structure_, charge_density_real, number_of_spin_components);
    }

  private:
    std::vector<Real> compute_hartree_potential(EffectivePotentialResult& output,
                                                std::vector<Complex>& hartree_potential_g) const {
        int number_of_g_vectors = planewave_basis_.number_of_g_vectors();
        int first_nonzero_g_index = planewave_basis_.first_nonzero_g_index();
        Real cell_volume = crystal_structure_.cell_volume();
        Real two_pi_over_lattice_parameter_squared =
            crystal_structure_.two_pi_over_lattice_parameter_squared();

        hartree_potential_g.assign(number_of_g_vectors, Complex(0.0, 0.0));
        Real hartree_energy_local = 0.0;
        bool is_gamma_only = planewave_basis_.is_gamma_only();
        for (int g_vector_index = first_nonzero_g_index; g_vector_index < number_of_g_vectors;
             ++g_vector_index) {
            Real g_squared = planewave_basis_.g_vectors()[g_vector_index].magnitude_squared *
                             two_pi_over_lattice_parameter_squared;
            Real prefactor =
                constants::electron_charge_squared_rydberg * constants::four_pi / g_squared;
            hartree_potential_g[g_vector_index] =
                output.charge_density_g[g_vector_index] * prefactor;
            /**
             * For gamma-only half-sphere: double the energy contribution since
             * each G≠0 represents both G and -G, and |ρ(-G)|² = |ρ(G)|².
             */
            Real gamma_factor = is_gamma_only ? 2.0 : 1.0;
            hartree_energy_local +=
                std::norm(output.charge_density_g[g_vector_index]) * prefactor * gamma_factor;
        }
        output.hartree_energy = hartree_energy_local * 0.5 * cell_volume;

        std::vector<Real> hartree_potential_real;
        planewave_basis_.rho_g_to_r(hartree_potential_g, hartree_potential_real);
        return hartree_potential_real;
    }

    /**
     * Combine Hartree, exchange-correlation and ionic local potentials into the
     * real-space effective potential per spin and its reciprocal-space projections.
     */
    void assemble_effective_potential(
        const std::vector<Real>& hartree_potential_real,
        const std::vector<Complex>& hartree_potential_g,
        const std::vector<std::vector<Real>>& exchange_correlation_potential_by_spin,
        int number_of_spin_components,
        const std::vector<Complex>& local_ionic_potential_g,
        EffectivePotentialResult& output) const {
        // Cache the local ionic potential FFT (constant during SCF)
        if (cached_local_ionic_potential_real_.empty()) {
            planewave_basis_.rho_g_to_r(local_ionic_potential_g,
                                        cached_local_ionic_potential_real_);
        }
        int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        const auto& local_potential_real_space = cached_local_ionic_potential_real_;

        output.real_space_potential.resize(number_of_spin_components);
        for (int spin_index = 0; spin_index < number_of_spin_components; ++spin_index) {
            output.real_space_potential[spin_index].resize(local_grid_points);
            for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
                output.real_space_potential[spin_index][grid_index] =
                    hartree_potential_real[grid_index] +
                    exchange_correlation_potential_by_spin[spin_index][grid_index] +
                    local_potential_real_space[grid_index];
            }
        }

        std::vector<Real> spin_averaged_potential(local_grid_points, 0.0);
        for (int spin_index = 0; spin_index < number_of_spin_components; ++spin_index) {
            for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
                spin_averaged_potential[grid_index] +=
                    output.real_space_potential[spin_index][grid_index] / number_of_spin_components;
            }
        }
        planewave_basis_.rho_r_to_g(spin_averaged_potential, output.total_potential_g);

        /**
         * Each channel's own potential, transformed separately. Kept alongside
         * the average rather than replacing it: the average is still what the
         * norm-conserving path and the checkpoint format expect, and it is the
         * correct thing for an unpolarized cell.
         */
        output.total_potential_g_by_spin.resize(number_of_spin_components);
        if (number_of_spin_components == 1) {
            // One channel: its potential is the average above, bit for bit (x / 1 == x).
            output.total_potential_g_by_spin[0] = output.total_potential_g;
        } else {
            for (int spin_index = 0; spin_index < number_of_spin_components; ++spin_index) {
                planewave_basis_.rho_r_to_g(output.real_space_potential[spin_index],
                                            output.total_potential_g_by_spin[spin_index]);
            }
        }

        /**
         * V_xc averaged over spin, in G-space, as V_eff - V_H - V_loc: the transform is linear
         * and the grid holds the whole G sphere, so this is the transform of the real-space
         * difference it replaces, to rounding, without a transform (and an all-reduce of
         * every G-vector) of its own.
         */
        const std::size_t number_of_g_vectors = output.total_potential_g.size();
        output.exchange_correlation_potential_g.assign(number_of_g_vectors, Complex(0.0, 0.0));
        for (std::size_t g_vector_index = 0; g_vector_index < number_of_g_vectors;
             ++g_vector_index) {
            Complex local_ionic = g_vector_index < local_ionic_potential_g.size()
                                      ? local_ionic_potential_g[g_vector_index]
                                      : Complex(0.0, 0.0);
            output.exchange_correlation_potential_g[g_vector_index] =
                output.total_potential_g[g_vector_index] - hartree_potential_g[g_vector_index] -
                local_ionic;
        }
    }
};

} // namespace q3
