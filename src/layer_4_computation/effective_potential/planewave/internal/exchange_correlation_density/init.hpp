#pragma once

/**
 * PlanewaveExchangeCorrelationDensity — the density exchange-correlation acts
 * on, in the forms one plane-wave evaluation reads it in.
 *
 * Per spin channel: on the grid points this process owns; in compact
 * reciprocal space (this rank's G-vectors, in the basis' local layout), which
 * is all a gradient needs; and as its Cartesian gradient, taken the first time
 * it is asked for. Beside it the valence density, which the term ∫ V_xc ρ_valence
 * that the total energy subtracts from the band energy integrates.
 *
 * Which density that is depends on the pseudopotentials, so it is a variant,
 * chosen by create_planewave_exchange_correlation_density():
 *
 *   ValencePlanewaveExchangeCorrelationDensity        the valence density itself
 *   CoreCorrectedPlanewaveExchangeCorrelationDensity  the valence density plus the
 *                                                     datasets' core charge
 *
 * The kinetic energy density a functional reads belongs to the density it
 * reads, so the variant also says what τ the density beyond the valence
 * carries, and pushes what a derivative with respect to τ implies through it.
 * The valence density carries none, and its variant does nothing for it; the
 * core-corrected one asks the PlanewaveCoreKineticEnergyDensity it was given.
 *
 * That share makes the potential the valence density feels and the one the
 * charge beyond it feels two different things, when the share depends on the
 * valence density in a way the other charge does not repeat. The variant keeps
 * the difference and gives the second potential, core_charge_potential_g(),
 * which the force and stress of a nonlinear core correction contract the core
 * charge with.
 */

#include <complex>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"

namespace q3 {

/// The density one exchange-correlation evaluation reads, with its gradient.
class PlanewaveExchangeCorrelationDensity {
  public:
    virtual ~PlanewaveExchangeCorrelationDensity() = default;

    /// 1 for an unpolarized density, 2 for a collinear spin-polarized one.
    [[nodiscard]] virtual int number_of_spin_components() const = 0;

    /// One channel of the density exchange-correlation acts on, on the owned grid points.
    [[nodiscard]] virtual const std::vector<Real>& density(int spin_index) const = 0;

    /// The same channel in compact reciprocal space.
    [[nodiscard]] virtual const std::vector<Complex>& density_g(int spin_index) const = 0;

    /// One channel of the valence density, on the owned grid points.
    [[nodiscard]] virtual const std::vector<Real>& valence_density(int spin_index) const = 0;

    /// ∇ρ of one channel of density(), taken in reciprocal space the first time it is asked for.
    [[nodiscard]] virtual const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int spin_index) = 0;

    /**
     * Add to `kinetic_energy_density`, the valence τ of one channel, the τ that
     * the density beyond the valence carries.
     */
    virtual void add_kinetic_energy_density_share(int spin_index,
                                                  std::vector<Real>& kinetic_energy_density) = 0;

    /**
     * Push into `evaluation`, as density and density-gradient derivatives, what
     * `derivative` (∂e/∂τ of one channel) implies through that share of τ.
     */
    virtual void
    push_kinetic_energy_density_share_derivative(int spin_index,
                                                 const std::vector<Real>& derivative,
                                                 ExchangeCorrelationEvaluation& evaluation) = 0;

    /**
     * ∂E_xc/∂ρ_core in reciprocal space, averaged over spin, by global G-vector
     * index: the potential a change of the charge beyond the valence feels, with
     * the valence density and the orbitals' τ held fixed.
     * `exchange_correlation_potential_g` is the spin-averaged V_xc of the
     * evaluation this density served, ∂E_xc/∂ρ_valence, which it is equal to
     * unless a derivative with respect to τ was pushed through a share of τ.
     */
    [[nodiscard]] virtual std::vector<Complex>
    core_charge_potential_g(const std::vector<Complex>& exchange_correlation_potential_g) const = 0;
};

} // namespace q3
