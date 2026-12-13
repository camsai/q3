#pragma once

/**
 * CoreCorrectedComputedPlanewaveKineticEnergyDensitySource — τ built from the
 * orbitals of a run whose valence density is not a density of orbitals alone.
 *
 * ComputedPlanewaveKineticEnergyDensitySource keeps the orbitals' τ consistent
 * with the density a functional is evaluated at by moving its von Weizsäcker
 * part, |∇ρ|²/(8ρ), from the orbitals' density to that one. That divides by
 * the density, which is safe for a density of orbitals: it is positive, and
 * its gradient vanishes where it does.
 *
 * A PAW run's valence density on the grid is the pseudo orbitals' density plus
 * the compensation charge, and that sum passes through zero inside the
 * spheres with a gradient that does not. Taken with it, the von Weizsäcker
 * term was 10⁹ and larger at such points while exchange-correlation, which
 * sees the pseudized core charge there as well, was evaluated at an ordinary
 * density: silicon's first potential carried a τ of 1.4e9, and from one
 * iteration to the next the τ handed to the functional ranged from −4.5e17 to
 * 3e11.
 *
 * So here the term is taken with the density exchange-correlation sees: the
 * valence density plus the core charge, split equally between the spin
 * channels as everywhere else. With the datasets' pseudized core under it
 * that density stays positive. The shift still vanishes at self-consistency,
 * where the two densities are the same, so the τ a converged run's functional
 * reads is the orbitals' own, to which the density object adds the core's.
 *
 * Before the first orbitals exist, the estimate is the Thomas–Fermi–von
 * Weizsäcker τ of that same density, core charge included, and the density
 * object then adds the core's own τ to it: the first potential counts the
 * core's τ twice. It is a starting guess, replaced as soon as there are
 * orbitals, so it moves where the cycle starts and not where it converges.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/quantum_system/kohn_sham/planewave/init.hpp"
#include "layer_4_computation/charge_density/planewave/brillouin_zone_sum_symmetrizer.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/computed.hpp"

namespace q3 {

/// τ from the orbitals, kept consistent with the valence density plus the core charge.
class CoreCorrectedComputedPlanewaveKineticEnergyDensitySource
    : public ComputedPlanewaveKineticEnergyDensitySource {
  public:
    /**
     * As ComputedPlanewaveKineticEnergyDensitySource, with
     * `core_charge_density_real`, the core charge exchange-correlation sees on
     * the owned grid points (empty when no dataset has one), borrowed like
     * everything else for the lifetime of this object.
     */
    CoreCorrectedComputedPlanewaveKineticEnergyDensitySource(
        const PlanewaveBasis& basis,
        const Crystal& crystal_structure,
        const KPointsGrid& kpoint_grid,
        const PlanewaveKohnShamQuantumSystem& quantum_system,
        const std::vector<std::vector<Real>>& charge_density_by_spin,
        PlanewaveBrillouinZoneSumSymmetrizer brillouin_zone_sum_symmetrizer,
        const std::vector<Real>& core_charge_density_real)
        : ComputedPlanewaveKineticEnergyDensitySource(basis,
                                                      crystal_structure,
                                                      kpoint_grid,
                                                      quantum_system,
                                                      charge_density_by_spin,
                                                      brillouin_zone_sum_symmetrizer)
        , core_charge_density_real_(core_charge_density_real) {}

  protected:
    /// The valence density plus each channel's share of the core charge.
    [[nodiscard]] std::vector<std::vector<Real>>
    consistency_density(const std::vector<std::vector<Real>>& valence_by_spin) const override {
        std::vector<std::vector<Real>> with_core_charge = valence_by_spin;
        const Real share = 1.0 / static_cast<Real>(valence_by_spin.size());
        for (std::vector<Real>& channel : with_core_charge) {
            // An empty core charge adds nothing: the loop runs over its points.
            for (std::size_t point = 0; point < core_charge_density_real_.size(); ++point) {
                channel[point] += share * core_charge_density_real_[point];
            }
        }
        return with_core_charge;
    }

  private:
    const std::vector<Real>& core_charge_density_real_;
};

} // namespace q3
