#pragma once

/**
 * ComputedPlanewaveKineticEnergyDensitySource — τ built from the SCF's
 * own orbitals, when a functional asks for it.
 *
 * It is the source of a run whose functional reads τ (a run whose functional
 * does not gets NullPlanewaveKineticEnergyDensitySource instead).
 *
 * The τ a functional reads is an estimate for the density it is evaluated at,
 * which the self-consistent cycle mixes and no orbitals have
 * (PlanewaveKineticEnergyDensityEstimate). The estimate changes with the
 * orbitals, and is replaced, not flagged:
 *
 *   until the first orbitals_changed() ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate,
 *                                        from the starting density alone, since the first
 *                                        potential is needed before any orbital exists
 *   from then on VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate, the orbitals' τ with
 * its von Weizsäcker part moved to the current density
 *
 * The orbitals' τ costs three transforms per occupied band and is built once
 * per set of orbitals, when orbitals_changed() reports them. The orbitals of a
 * symmetry-reduced or pool-distributed k-point set give an incomplete τ,
 * exactly as they give an incomplete density, and it is completed the same
 * way, by the run's PlanewaveBrillouinZoneSumSymmetrizer.
 *
 * τ is not mixed, and the v_τ in the Hamiltonian is the one the functional
 * returned for the τ of the diagonalization before, so the density residual
 * alone cannot show that the cycle is converged. Each orbitals_changed()
 * therefore measures how far the orbitals' τ moved since the one before it
 * (kinetic_energy_density_residual()), weighted by the v_τ these orbitals were
 * solved in, and residual() reports it for the cycle's convergence test.
 *
 * Two different τ are therefore kept. The orbitals' own, unadjusted, is what
 * the band energy contains through ⟨ψ|H_τ|ψ⟩ and so what potential_energy()
 * integrates. The adjusted one is what the functional reads, and is rebuilt for
 * every evaluation, because the density it is adjusted to changes between them.
 *
 * Which density τ is made consistent with is consistency_density()'s to say:
 * here the density of the orbitals themselves, which a norm-conserving run's
 * valence density is. A run whose valence density is not a density of
 * orbitals alone overrides it
 * (CoreCorrectedComputedPlanewaveKineticEnergyDensitySource).
 */

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/quantum_system/kohn_sham/planewave/init.hpp"
#include "layer_4_computation/charge_density/planewave/brillouin_zone_sum_symmetrizer.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/detached.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/accumulator.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/thomas_fermi_weizsaecker.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/von_weizsaecker_shifted.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/init.hpp"

namespace q3 {

/// τ from the current orbitals, with the v_τ a functional returned.
class ComputedPlanewaveKineticEnergyDensitySource : public PlanewaveKineticEnergyDensitySource {
  public:
    /**
     * `charge_density_by_spin` is the SCF's density, which τ is made
     * consistent with; `brillouin_zone_sum_symmetrizer` completes the orbitals' τ over
     * the k-points as the density is. Everything is borrowed for the lifetime
     * of this object.
     */
    ComputedPlanewaveKineticEnergyDensitySource(
        const PlanewaveBasis& basis,
        const Crystal& crystal_structure,
        const KPointsGrid& kpoint_grid,
        const PlanewaveKohnShamQuantumSystem& quantum_system,
        const std::vector<std::vector<Real>>& charge_density_by_spin,
        PlanewaveBrillouinZoneSumSymmetrizer brillouin_zone_sum_symmetrizer)
        : basis_(basis)
        , crystal_structure_(crystal_structure)
        , kpoint_grid_(kpoint_grid)
        , quantum_system_(quantum_system)
        , charge_density_by_spin_(charge_density_by_spin)
        , brillouin_zone_sum_symmetrizer_(brillouin_zone_sum_symmetrizer)
        , estimate_(std::make_unique<ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate>(
              basis, crystal_structure)) {}

    /// τ of one spin channel for the functional, consistent with the current density.
    [[nodiscard]] const std::vector<Real>& values(int spin_index) const override {
        if (values_by_spin_.empty()) {
            values_by_spin_ = estimate_->values_for(consistency_density(charge_density_by_spin_));
        }
        return values_by_spin_[static_cast<std::size_t>(spin_index)];
    }

    /// Accumulate ∂e/∂τ of one spin channel for the Hamiltonian.
    void add_derivative(int spin_index, const std::vector<Real>& derivative) override {
        if (derivative_by_spin_.empty()) {
            derivative_by_spin_.assign(charge_density_by_spin_.size(), {});
        }
        std::vector<Real>& total = derivative_by_spin_[static_cast<std::size_t>(spin_index)];
        if (total.empty()) {
            total.assign(derivative.size(), 0.0);
        }
        if (derivative.size() != total.size()) {
            throw std::invalid_argument(
                "A kinetic-energy-density derivative must cover the grid: expected " +
                std::to_string(total.size()) + " values, got " + std::to_string(derivative.size()));
        }
        for (std::size_t point = 0; point < total.size(); ++point) {
            total[point] += derivative[point];
        }
    }

    /**
     * New orbitals, whose density is `orbital_density_by_spin`: build their τ,
     * complete over the k-points, and estimate from it from now on.
     */
    void orbitals_changed(const std::vector<std::vector<Real>>& orbital_density_by_spin) override {
        const PlanewaveKineticEnergyDensityAccumulator accumulator(
            basis_, crystal_structure_, kpoint_grid_, quantum_system_);
        std::vector<std::vector<Real>> orbital_values_by_spin = accumulator.accumulate(
            quantum_system_.number_of_bands(), static_cast<int>(charge_density_by_spin_.size()));
        brillouin_zone_sum_symmetrizer_.sum_over_pools_and_symmetrize(orbital_values_by_spin);
        residual_ = residual_against_previous_orbitals(orbital_values_by_spin);
        estimate_ = std::make_unique<VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate>(
            std::move(orbital_values_by_spin),
            consistency_density(orbital_density_by_spin),
            basis_,
            crystal_structure_);
        values_by_spin_.clear();
    }

    /// How far the orbitals' τ moved at the last orbitals_changed(), in Rydberg.
    [[nodiscard]] Real residual() const override {
        return residual_;
    }

    /// Forget the v_τ of the previous evaluation, and the τ adjusted to its density.
    void begin_evaluation() override {
        derivative_by_spin_.clear();
        values_by_spin_.clear();
    }

    /// Give `diagonalizer` v_τ of one channel from the last evaluation.
    void hand_kinetic_potential_to(PlanewaveDiagonalizer& diagonalizer,
                                   int spin_index) const override {
        diagonalizer.set_kinetic_potential(
            evaluated_derivative().at(static_cast<std::size_t>(spin_index)));
    }

    /**
     * ∫ v_τ τ d³r over the cell and both spins, in Rydberg, with the orbitals'
     * own τ: that, not the adjusted one, is what the band energy holds through
     * ⟨ψ|H_τ|ψ⟩.
     */
    [[nodiscard]] Real potential_energy() const override {
        const std::vector<std::vector<Real>>& derivative_by_spin = evaluated_derivative();
        const std::vector<std::vector<Real>>& of_orbitals = estimate_->orbital_values();
        Real energy = 0.0;
        for (std::size_t spin = 0; spin < derivative_by_spin.size(); ++spin) {
            const std::vector<Real>& kinetic_energy_density = of_orbitals[spin];
            const std::vector<Real>& potential = derivative_by_spin[spin];
            for (std::size_t point = 0; point < potential.size(); ++point) {
                energy += potential[point] * kinetic_energy_density[point];
            }
        }
        return energy * crystal_structure_.cell_volume() /
               static_cast<Real>(basis_.fft_rho().total_grid_points());
    }

    /// The τ the functional read and the v_τ it gave.
    void last_evaluation(std::vector<std::vector<Real>>& kinetic_energy_density_by_spin,
                         std::vector<std::vector<Real>>& derivative_by_spin) const override {
        derivative_by_spin = evaluated_derivative();
        kinetic_energy_density_by_spin.clear();
        for (std::size_t spin = 0; spin < derivative_by_spin.size(); ++spin) {
            kinetic_energy_density_by_spin.push_back(values(static_cast<int>(spin)));
        }
    }

    /// A copy of the current τ, collecting its own ∂e/∂τ.
    [[nodiscard]] std::unique_ptr<ExchangeCorrelationEvaluationKineticEnergyDensity>
    detached() const override {
        std::vector<std::vector<Real>> kinetic_energy_density_by_spin;
        for (std::size_t spin = 0; spin < charge_density_by_spin_.size(); ++spin) {
            kinetic_energy_density_by_spin.push_back(values(static_cast<int>(spin)));
        }
        return std::make_unique<DetachedExchangeCorrelationEvaluationKineticEnergyDensity>(
            std::move(kinetic_energy_density_by_spin));
    }

  protected:
    /**
     * The density whose von Weizsäcker value τ is made consistent with, for
     * the valence density `valence_by_spin` (the mixed one a functional is
     * about to be evaluated at, or the orbitals' own): that density itself.
     * The estimates divide by it, so it has to be a density that stays
     * positive wherever the functional is evaluated, as a density of orbitals
     * does. Asked once per evaluation and once per set of orbitals, so the
     * copy it returns costs nothing beside building τ.
     */
    [[nodiscard]] virtual std::vector<std::vector<Real>>
    consistency_density(const std::vector<std::vector<Real>>& valence_by_spin) const {
        return valence_by_spin;
    }

  private:
    /**
     * v_τ of the last evaluation, [spin][grid point]. Asked for only after the
     * functional was evaluated, which pushes it, so its absence is a fault in the
     * cycle rather than a kind of functional.
     */
    [[nodiscard]] const std::vector<std::vector<Real>>& evaluated_derivative() const {
        if (derivative_by_spin_.empty()) {
            throw std::logic_error(
                "The kinetic potential v_tau was asked for before the functional that reads "
                "the kinetic energy density was evaluated.");
        }
        return derivative_by_spin_;
    }

    /**
     * The residual of `orbital_values_by_spin`, the τ of the orbitals just
     * reported, against the τ of the orbitals before them, weighted by the v_τ
     * of the last evaluation: the one in the Hamiltonian these orbitals were
     * solved with. Unmeasured when either is missing -- before a second
     * set of orbitals (the estimate says so), or when no functional has returned
     * a v_τ yet -- since then nothing shows τ to be stationary.
     */
    [[nodiscard]] Real residual_against_previous_orbitals(
        const std::vector<std::vector<Real>>& orbital_values_by_spin) const {
        if (derivative_by_spin_.empty()) {
            return unmeasured_kinetic_energy_density_residual;
        }
        return estimate_->residual_of(orbital_values_by_spin, derivative_by_spin_);
    }

    const PlanewaveBasis& basis_;
    const Crystal& crystal_structure_;
    const KPointsGrid& kpoint_grid_;
    const PlanewaveKohnShamQuantumSystem& quantum_system_;
    const std::vector<std::vector<Real>>& charge_density_by_spin_;
    PlanewaveBrillouinZoneSumSymmetrizer brillouin_zone_sum_symmetrizer_;
    /// How τ is estimated for a density: from the density until orbitals exist, then from them.
    std::unique_ptr<PlanewaveKineticEnergyDensityEstimate> estimate_;
    /// τ per spin as the functional reads it; empty until built for the current evaluation.
    mutable std::vector<std::vector<Real>> values_by_spin_;
    std::vector<std::vector<Real>> derivative_by_spin_;
    /// The change of the orbitals' τ at the last orbitals_changed(); unconverged until measured.
    Real residual_{unmeasured_kinetic_energy_density_residual};
};

} // namespace q3
