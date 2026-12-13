#pragma once

/**
 * VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate — the τ of the last
 * diagonalization's orbitals, made consistent with the density a functional
 * sees.
 *
 * τ is not mixed, but the density is, and the bound τ ≥ |∇ρ|²/(8ρ) holds only
 * between a τ and its own density: handed the mixed ρ with the orbitals' τ,
 * TPSS left the second iteration at +24 Ry. So the von Weizsäcker part is
 * moved from the orbitals' density to the one asked about,
 *
 *     τ = τ_orbitals − τ_W[ρ_orbitals] + τ_W[ρ],
 *
 * which keeps the bound for any mixture, leaves the orbital-dependent remainder
 * untouched, and changes nothing at self-consistency, where the two densities
 * are the same.
 *
 * The orbitals' own τ, unadjusted, is kept as well: it is what the band energy
 * holds through ⟨ψ|H_τ|ψ⟩.
 */

#include <cstddef>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"

namespace q3 {

/// The orbitals' τ with its von Weizsäcker part moved to the density asked about.
class VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate
    : public PlanewaveKineticEnergyDensityEstimate {
  public:
    /**
     * `orbital_values_by_spin` is the orbitals' τ, complete over the k-points,
     * and `orbital_density_by_spin` the density of the same orbitals, both on
     * the density grid of `basis`; `basis` and `crystal_structure` are borrowed.
     */
    VonWeizsaeckerShiftedPlanewaveKineticEnergyDensityEstimate(
        std::vector<std::vector<Real>> orbital_values_by_spin,
        const std::vector<std::vector<Real>>& orbital_density_by_spin,
        const PlanewaveBasis& basis,
        const Crystal& crystal_structure)
        : point_volume_(crystal_structure.cell_volume() /
                        static_cast<Real>(basis.fft_rho().total_grid_points()))
        , von_weizsaecker_(basis, crystal_structure)
        , orbital_values_by_spin_(std::move(orbital_values_by_spin))
        , von_weizsaecker_of_orbital_density_(von_weizsaecker_.values(orbital_density_by_spin)) {}

    /// τ_orbitals − τ_W[ρ_orbitals] + τ_W[ρ] for `density_by_spin` as ρ.
    [[nodiscard]] std::vector<std::vector<Real>>
    values_for(const std::vector<std::vector<Real>>& density_by_spin) const override {
        std::vector<std::vector<Real>> kinetic_energy_density = orbital_values_by_spin_;
        const std::vector<std::vector<Real>> of_density = von_weizsaecker_.values(density_by_spin);
        for (std::size_t spin = 0; spin < kinetic_energy_density.size(); ++spin) {
            for (std::size_t point = 0; point < kinetic_energy_density[spin].size(); ++point) {
                kinetic_energy_density[spin][point] +=
                    of_density[spin][point] - von_weizsaecker_of_orbital_density_[spin][point];
            }
        }
        return kinetic_energy_density;
    }

    /// The orbitals' own τ.
    [[nodiscard]] const std::vector<std::vector<Real>>& orbital_values() const override {
        return orbital_values_by_spin_;
    }

    /// The change from these orbitals' τ to the later ones', as kinetic_energy_density_residual().
    [[nodiscard]] Real
    residual_of(const std::vector<std::vector<Real>>& later_orbital_values_by_spin,
                const std::vector<std::vector<Real>>& kinetic_potential_by_spin) const override {
        return kinetic_energy_density_residual(orbital_values_by_spin_,
                                               later_orbital_values_by_spin,
                                               kinetic_potential_by_spin,
                                               point_volume_);
    }

  private:
    /// The volume of one density grid point, bohr³.
    Real point_volume_;
    PlanewaveVonWeizsaeckerKineticEnergyDensity von_weizsaecker_;
    std::vector<std::vector<Real>> orbital_values_by_spin_;
    /// τ_W of the orbitals' own density.
    std::vector<std::vector<Real>> von_weizsaecker_of_orbital_density_;
};

} // namespace q3
