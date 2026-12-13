#pragma once

/**
 * PlanewaveKineticEnergyDensitySource — the τ of a running SCF.
 *
 * What the SCF iterator gives the functional as its
 * ExchangeCorrelationEvaluationKineticEnergyDensity, with the things the cycle needs
 * around an evaluation:
 *
 *   orbitals_changed(ρ)                a diagonalization produced new orbitals, whose
 *                                      density is ρ; τ is stale
 *   residual()                         how far the orbitals' τ moved at the last
 *                                      orbitals_changed(): the cycle is not converged
 *                                      while it is above the threshold
 *   begin_evaluation()                 a new potential is about to be built; forget the
 *                                      old ∂e/∂τ
 *   hand_kinetic_potential_to(solver)  give the solver v_τ of one spin channel
 *   potential_energy()                 ∫ v_τ τ, which enters the band energy and is
 *                                      taken out of the total again as double counting
 *   last_evaluation()                  the τ and v_τ of the last evaluation, for a
 *                                      checkpoint
 *   detached()                         τ for a one-off evaluation that must not touch
 *                                      this cycle's v_τ
 *   operator_beyond_local_potential()  the part of the exchange-correlation operator a
 *                                      local V_xc(r) does not hold, if there is one
 *   dropped_for_functional_of_the_density()
 *                                      the run's functional does not read τ, and the
 *                                      null source is about to replace this one
 *
 * Whether the functional reads τ is decided once, when the run starts, by
 * create_planewave_kinetic_energy_density_source(), which picks one of:
 *
 *   NullPlanewaveKineticEnergyDensitySource         the functional does not read τ: no v_τ, no
 *                                                   term, nothing saved
 *   ComputedPlanewaveKineticEnergyDensitySource     builds τ from the orbitals
 *   CheckpointPlanewaveKineticEnergyDensitySource   τ and v_τ from a checkpoint, frozen, for a non-
 *                                                   self-consistent pass
 *   RefusingPlanewaveKineticEnergyDensitySource     τ cannot be had here: the first use stops the
 *                                                   run, saying why
 *
 * so nothing downstream asks again, and a v_τ that reaches a solver is always one
 * a functional gave.
 */

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/init.hpp"

namespace q3 {

/// τ and v_τ as the self-consistent cycle carries them between its steps.
class PlanewaveKineticEnergyDensitySource
    : public ExchangeCorrelationEvaluationKineticEnergyDensity {
  public:
    /**
     * The orbitals or their occupations changed, and `orbital_density_by_spin` is
     * the density they give (before any mixing): τ must be rebuilt before it is
     * read again.
     */
    virtual void
    orbitals_changed(const std::vector<std::vector<Real>>& orbital_density_by_spin) = 0;

    /**
     * How far the orbitals' τ moved between the last two orbitals_changed()
     * calls, in Rydberg and second order in the change, so that it is compared
     * with the same threshold as the density residual
     * (kinetic_energy_density_residual() says how it is measured and why). τ is
     * not mixed and v_τ lags it by one diagonalization, so a small density
     * residual does not show that τ is stationary; this does. Zero for a source
     * whose τ cannot move, and unmeasured_kinetic_energy_density_residual until
     * two sets of orbitals have been seen.
     */
    [[nodiscard]] virtual Real residual() const = 0;

    /// Start a new evaluation of the functional: discard the previous ∂e/∂τ.
    virtual void begin_evaluation() = 0;

    /// Give `diagonalizer` v_τ of `spin_index` for the solves that follow.
    virtual void hand_kinetic_potential_to(PlanewaveDiagonalizer& diagonalizer,
                                           int spin_index) const = 0;

    /// ∫ v_τ τ d³r summed over spin, in Rydberg.
    [[nodiscard]] virtual Real potential_energy() const = 0;

    /**
     * The τ the functional last read and the v_τ it returned, [spin][grid point],
     * written into the two arguments for a checkpoint; a source without them
     * leaves both empty.
     */
    virtual void last_evaluation(std::vector<std::vector<Real>>& kinetic_energy_density_by_spin,
                                 std::vector<std::vector<Real>>& derivative_by_spin) const = 0;

    /**
     * The current τ for an evaluation outside the cycle (the exported V_xc), whose
     * ∂e/∂τ is collected apart and never reaches this source's v_τ.
     */
    [[nodiscard]] virtual std::unique_ptr<ExchangeCorrelationEvaluationKineticEnergyDensity>
    detached() const = 0;

    /**
     * The part of the exchange-correlation operator that a local potential
     * V_xc(r) does not hold, named for a refusal; none when V_xc(r) is the whole
     * operator. A source that hands a solver v_τ stands for the term
     * −½∇·(v_τ∇ψ), which is in every eigenvalue and in no V_xc(r): whatever is
     * given V_xc(r) as the exchange-correlation operator (a mean-field export)
     * asks here first. Only the null source answers none.
     */
    [[nodiscard]] virtual std::optional<std::string> operator_beyond_local_potential() const {
        return "the kinetic-potential term -1/2 div(v_tau grad), which acts on the orbitals "
               "and is not part of the local potential V_xc(r)";
    }

    /**
     * The run's functional, reported as `functional_name`, does not read τ, and
     * the null source is about to replace this one
     * (create_planewave_kinetic_energy_density_source()). Nothing to do for a
     * source the run built for itself. A source that stands for a Hamiltonian
     * already converged with v_τ refuses here: dropping it would change that
     * Hamiltonian without a word.
     */
    virtual void
    dropped_for_functional_of_the_density(const std::string& /*functional_name*/) const {}
};

} // namespace q3
