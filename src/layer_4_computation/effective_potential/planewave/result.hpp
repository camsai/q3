#pragma once

/**
 * EffectivePotentialResult — result of an effective-potential evaluation.
 *
 * Holds the charge density, effective potential in real and reciprocal space,
 * and the associated energy contributions, all in Rydberg atomic units.
 */

#include <optional>
#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

struct EffectivePotentialResult {
    std::vector<Complex> charge_density_g;               // total charge density in reciprocal space
    std::vector<std::vector<Real>> real_space_potential; // effective potential per spin
    std::vector<Complex> total_potential_g;              // spin-averaged effective potential

    /**
     * The same potential per spin channel, un-averaged.
     *
     * `total_potential_g` above is the average over channels, which is what the
     * ultrasoft D matrix was historically built from. That average is exact for
     * a non-magnetic cell and wrong for a magnetic one: D_ij = D_ion +
     * ∫v_eff·Q_ij inherits v_eff's spin dependence, so a shared D leaves both
     * channels feeling the same nonlocal potential and the moment collapses.
     *
     * One entry per spin component; for an unpolarized run it has a single
     * entry equal to `total_potential_g`.
     */
    std::vector<std::vector<Complex>> total_potential_g_by_spin;
    std::vector<Complex> exchange_correlation_potential_g;
    /**
     * ∂E_xc/∂ρ_core, spin-averaged, in G-space: what a charge added to the
     * density exchange-correlation sees feels at a fixed valence density and
     * fixed orbitals. The force and stress of a nonlinear core correction
     * contract the core charge with this, not with V_xc above. The two are the
     * same unless the functional reads the kinetic energy density and there is
     * a core charge, whose share of τ depends on the valence density alone in
     * part (CoreCorrectedPlanewaveExchangeCorrelationDensity).
     */
    std::vector<Complex> core_charge_exchange_correlation_potential_g;
    Real hartree_energy = 0.0;
    Real exchange_correlation_energy = 0.0;
    Real exchange_correlation_potential_energy = 0.0;
    /**
     * ∂E_xc/∂R_a at a fixed density, Rydberg per bohr, one entry per atom: what a
     * functional organised around atoms pushed
     * (ExchangeCorrelationEvaluation::add_position_derivative). Absent for a
     * functional of the density alone.
     */
    std::optional<std::vector<Vector3D>> exchange_correlation_position_derivative;
};

} // namespace q3
