#pragma once

/**
 * XCFunctional — the exchange-correlation energy as a functional of fields on the cell.
 *
 * One method defines a functional: evaluate(). It is handed an
 * ExchangeCorrelationEvaluation, from which it *pulls* the fields it depends on
 * (the density, its gradient, the grid) and to which it *pushes* the derivatives
 * of its energy with respect to them. Nothing here says how a functional
 * computes; that is the whole point of the base:
 *
 *   XCFunctional
 *    ├─ semilocal/                                the value at a point depends on that point alone
 *    │   ├─ SemilocalExchangeCorrelationFunctional    point by point (LibXC: LDA, GGA)
 *    │   └─ MetaGGAExchangeCorrelationFunctional      reads τ too (LibXC: meta-GGA)
 *    ├─ MachineLearnedExchangeCorrelationFunctional   features → model → derivatives
 *    └─ SummedExchangeCorrelationFunctional       a base functional plus corrections
 *
 * A consumer that can only work with a functional evaluated point by point asks
 * for its pointwise form. The PAW one-center terms, on their radial grids, take
 * either pointwise form there is, with or without the kinetic energy density:
 * they hand a PointwiseFormReceiver to give_pointwise_form_to(), and the
 * functional gives it the one it has, or tells it that it has none, which the
 * receiver refuses in the words of what it wanted the form for. The
 * gradient-correction stress needs the form without τ and asks for
 * pointwise(), which the base refuses with the functional's name; a run skips
 * the stress before it asks, with the reason missing_stress_term() gives. No
 * consumer tests what kind of functional it was given.
 *
 * Units are Q3's runtime ones: energies in Rydberg, lengths in bohr, densities in
 * electrons per bohr³.
 */

#include <optional>
#include <stdexcept>
#include <string>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/pointwise_form_receiver.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"

namespace q3 {

/// Abstract base class for exchange-correlation functionals.
class XCFunctional {
  public:
    virtual ~XCFunctional() = default;

    /**
     * Evaluate the functional once.
     *
     * Returns the exchange-correlation energy of the grid points this process
     * owns, in Rydberg, and adds the matching derivatives to `evaluation`. The
     * call is additive on both sides -- it never resets what `evaluation` already
     * holds -- so several functionals can be evaluated into one potential.
     */
    [[nodiscard]] virtual Real evaluate(ExchangeCorrelationEvaluation& evaluation) const = 0;

    /**
     * This functional in its pointwise form without the kinetic energy
     * density.
     *
     * Refused here: only a functional whose value at a point depends on the
     * density and its gradient at that point alone can have one, and such a
     * functional overrides this. The stress tensor asks for it, and a run
     * skips the stress before it asks (missing_stress_term()).
     */
    [[nodiscard]] virtual const PointwiseExchangeCorrelation& pointwise() const {
        throw std::runtime_error(
            "The exchange-correlation functional '" + name() +
            "' has no point-by-point form of the density and its gradient alone.");
    }

    /**
     * Hand `receiver` this functional in the pointwise form it has, with or
     * without the kinetic energy density, by calling the take() that fits.
     *
     * Here a functional that couples distant points, which has neither form,
     * tells the receiver so (PointwiseFormReceiver::refuse()), and the receiver
     * refuses in its own words; a functional that has a form overrides this.
     */
    virtual void give_pointwise_form_to(PointwiseFormReceiver& receiver) const {
        receiver.refuse(name());
    }

    /**
     * Whether evaluate() reads the kinetic energy density.
     *
     * The run asks when it starts, in two factories: its τ-source factory
     * (create_planewave_kinetic_energy_density_source()) gives a functional
     * that reads τ a source built from the orbitals, and with it the
     * Hamiltonian term −½∇·(v_τ∇ψ), and any other functional the null source;
     * its core-τ factory (create_planewave_core_kinetic_energy_density())
     * gives the core charge the τ its datasets call for, or the null one.
     *
     * A functional that answers true pushes a τ derivative from every
     * evaluate(), zero where its energy does not depend on τ: the run then
     * applies that v_τ, and has no other way to learn that the functional reads τ.
     */
    [[nodiscard]] virtual bool reads_kinetic_energy_density() const {
        return false;
    }

    /**
     * The force term this functional leaves out of the forces a run computes,
     * and why; none when the forces are complete. A functional whose energy
     * depends on the atomic positions other than through the density has such
     * a term unless it differentiates that dependence completely.
     */
    [[nodiscard]] virtual std::optional<std::string> missing_force_term() const {
        return std::nullopt;
    }

    /**
     * The name of the dispersion-correction parameter set this functional is
     * meant to be used with ("pbe", "b3lyp5", ...): the damping parameters of
     * a D3 correction are fitted to one functional and are wrong for any
     * other. None when the functional names no set. The dispersion factory
     * (create_dispersion_calculator()) asks, and refuses a correction whose
     * parameters are not the ones named here.
     */
    [[nodiscard]] virtual std::optional<std::string> dispersion_parameter_set() const {
        return std::nullopt;
    }

    /**
     * Why no stress tensor can be computed with this functional; none when one
     * can. The stress's exchange-correlation terms are written for a functional
     * evaluated point by point, so a functional without that form (pointwise()
     * refuses) has no stress until it brings a strain derivative of its own: the
     * default says so, and a point-by-point functional overrides it.
     */
    [[nodiscard]] virtual std::optional<std::string> missing_stress_term() const {
        return "the exchange-correlation functional '" + name() +
               "' has no point-by-point form, which the stress tensor's exchange-correlation "
               "terms need";
    }

    /// The name results and logs report this functional by.
    [[nodiscard]] virtual std::string name() const = 0;
};

} // namespace q3
