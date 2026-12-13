#pragma once

/**
 * ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate — the τ of a
 * density before any orbitals exist: the Thomas-Fermi value plus the von
 * Weizsäcker one,
 *
 *     τ_σ = (3/10)(6π²)^(2/3) ρ_σ^(5/3) + |∇ρ_σ|² / (8 ρ_σ).
 *
 * The first potential of an SCF is needed before the first diagonalization, so
 * the first τ a functional reads is this one, of the starting density.
 *
 * The second term is not a refinement. Any τ built from orbitals satisfies
 * τ ≥ |∇ρ|²/(8ρ), and meta-GGAs are written for that range: the Thomas-Fermi
 * value alone falls below the bound wherever the density varies quickly, and
 * TPSS then returned a potential that sent the first iteration to +37 Ry and
 * the run to 1e43. The sum respects the bound everywhere and is exact for a
 * uniform gas.
 *
 * Per spin channel: an unpolarized field is two equal channels, each holding
 * half of it, for which the von Weizsäcker term of the total equals the sum of
 * the channels'.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"

namespace q3 {

/// Thomas-Fermi plus von Weizsäcker τ of a density; there are no orbitals yet.
class ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate
    : public PlanewaveKineticEnergyDensityEstimate {
  public:
    /// Estimate densities on the grid of `basis`; both arguments are borrowed.
    ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate(const PlanewaveBasis& basis,
                                                                const Crystal& crystal_structure)
        : von_weizsaecker_(basis, crystal_structure) {}

    /// Thomas-Fermi plus von Weizsäcker τ of each channel of `density_by_spin`.
    [[nodiscard]] std::vector<std::vector<Real>>
    values_for(const std::vector<std::vector<Real>>& density_by_spin) const override {
        const std::size_t spin_components = density_by_spin.size();
        const Real channels_per_field = 2.0 / static_cast<Real>(spin_components);
        const Real coefficient = constants::thomas_fermi_kinetic_energy_density_coefficient;
        const std::vector<std::vector<Real>> weizsaecker = von_weizsaecker_.values(density_by_spin);
        std::vector<std::vector<Real>> estimate(spin_components);
        for (std::size_t spin = 0; spin < spin_components; ++spin) {
            const std::vector<Real>& density = density_by_spin[spin];
            estimate[spin].resize(density.size());
            for (std::size_t point = 0; point < density.size(); ++point) {
                const Real channel_density = std::max(density[point], 0.0) / channels_per_field;
                estimate[spin][point] =
                    channels_per_field * coefficient * std::pow(channel_density, 5.0 / 3.0) +
                    weizsaecker[spin][point];
            }
        }
        return estimate;
    }

    /// Refused: no orbitals exist before the first diagonalization.
    [[nodiscard]] const std::vector<std::vector<Real>>& orbital_values() const override {
        throw std::logic_error(
            "The orbitals' kinetic energy density was asked for before any orbitals existed: "
            "the self-consistent cycle reported no diagonalization yet.");
    }

    /// Unmeasured: there are no earlier orbitals for τ to have settled against.
    [[nodiscard]] Real residual_of(
        const std::vector<std::vector<Real>>& /*later_orbital_values_by_spin*/,
        const std::vector<std::vector<Real>>& /*kinetic_potential_by_spin*/) const override {
        return unmeasured_kinetic_energy_density_residual;
    }

  private:
    PlanewaveVonWeizsaeckerKineticEnergyDensity von_weizsaecker_;
};

} // namespace q3
