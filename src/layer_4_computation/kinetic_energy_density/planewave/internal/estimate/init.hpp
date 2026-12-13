#pragma once

/**
 * PlanewaveKineticEnergyDensityEstimate — the τ that goes with a density the
 * self-consistent cycle hands a functional.
 *
 * The density a functional is evaluated at is the mixed one, and no orbitals
 * have it, so its τ is never known; it is estimated, in one of two ways:
 *
 *   ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate   before any orbitals exist: from
 *                                                                 the density alone
 *   VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate    from the orbitals
 * of the last diagonalization, made consistent with the density
 *
 * ComputedPlanewaveKineticEnergyDensitySource starts with the first and
 * replaces it with the second each time the orbitals change.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// τ for a density on the plane-wave grid, and the τ the band energy holds.
class PlanewaveKineticEnergyDensityEstimate {
  public:
    virtual ~PlanewaveKineticEnergyDensityEstimate() = default;

    /// τ per spin channel for `density_by_spin`, [spin][grid point], in Hartree per bohr³.
    [[nodiscard]] virtual std::vector<std::vector<Real>>
    values_for(const std::vector<std::vector<Real>>& density_by_spin) const = 0;

    /**
     * The orbitals' own τ, unadjusted, [spin][grid point]: what the band energy
     * holds through ⟨ψ|H_τ|ψ⟩. Refused by an estimate made before any orbitals.
     */
    [[nodiscard]] virtual const std::vector<std::vector<Real>>& orbital_values() const = 0;

    /**
     * How far `later_orbital_values_by_spin`, the τ of the next set of orbitals,
     * is from the τ of this estimate's own, in Rydberg
     * (kinetic_energy_density_residual()), weighted by
     * `kinetic_potential_by_spin`, the v_τ the later orbitals were solved in.
     * An estimate made before any orbitals has nothing to compare with and
     * reports unmeasured_kinetic_energy_density_residual: one set of orbitals
     * cannot show that τ is stationary.
     */
    [[nodiscard]] virtual Real
    residual_of(const std::vector<std::vector<Real>>& later_orbital_values_by_spin,
                const std::vector<std::vector<Real>>& kinetic_potential_by_spin) const = 0;
};

} // namespace q3
