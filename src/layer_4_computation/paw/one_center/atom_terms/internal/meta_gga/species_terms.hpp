#pragma once

/**
 * MetaGGAOneCenterSpeciesTerms — what the meta-GGA one-center terms keep of
 * one PAW species beside its context: everything of the dataset that a
 * functional of τ reads at every step and that does not depend on the
 * occupancies.
 *
 * The frozen core's τ, all-electron and pseudized (PawCoreKineticEnergyDensity,
 * which refuses a dataset whose core τ cannot be built), the pair functions
 * the valence τ and the τ part of D are both made of, and the two core
 * densities on the whole radial mesh. The τ part of D is integrated here,
 * against the species' own pair functions:
 *
 *     D^τ_ij = ½ Σ_LM G^LM_ij ∫ dr p^L_ij(r) T_LM(r),
 *
 * all-electron minus pseudo, with T_LM(r) = ∫ dΩ ∂e/∂τ Y_LM.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_3_representation/pseudopotential/paw/internal/core_kinetic_energy_density.hpp"
#include "layer_4_computation/kinetic_energy_density/one_center/internal/pair_functions.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/radial_poisson.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"

namespace q3 {
namespace paw_one_center {

/// One species' core τ, pair functions and core densities, for a functional of τ.
class MetaGGAOneCenterSpeciesTerms {
  public:
    /// For the dataset `paw`; refuses one whose core τ cannot be built.
    explicit MetaGGAOneCenterSpeciesTerms(const PawPseudopotential& paw)
        : core_kinetic_energy_density_(paw.core_kinetic_energy_density())
        , pair_functions_(paw)
        , all_electron_core_density_(paw.on_radial_mesh(paw.charge_core_all_electron.radial_values))
        , pseudo_core_density_(paw.on_radial_mesh(paw.charge_core.radial_values)) {}

    /// τ_c and τ̃_c of the frozen core.
    [[nodiscard]] const PawCoreKineticEnergyDensity& core_kinetic_energy_density() const {
        return core_kinetic_energy_density_;
    }

    /// p^L_ij(r) of the species' partial waves.
    [[nodiscard]] const OneCenterKineticEnergyDensityPairFunctions& pair_functions() const {
        return pair_functions_;
    }

    /// n_c on the whole radial mesh, zeros beyond what the dataset tabulates.
    [[nodiscard]] const std::vector<Real>& all_electron_core_density() const {
        return all_electron_core_density_;
    }

    /// ñ_c on the whole radial mesh, zeros beyond what the dataset tabulates.
    [[nodiscard]] const std::vector<Real>& pseudo_core_density() const {
        return pseudo_core_density_;
    }

    /// E_xc[n_c, τ_c] of the all-electron branch, for a convention that takes it out.
    [[nodiscard]] Real core_exchange_correlation_energy() const {
        return core_exchange_correlation_energy_;
    }

    /// Record E_xc[n_c, τ_c], which the variant evaluates once the species is built.
    void set_core_exchange_correlation_energy(Real energy) {
        core_exchange_correlation_energy_ = energy;
    }

    /**
     * Add D^τ_ij of one spin channel to `d_matrix`: each pair's functions p^L
     * against T_LM, all-electron minus pseudo, weighted ½ G^LM_ij.
     * `all_electron_potential_lm` and `pseudo_potential_lm` are T_LM of the
     * two branches, and `context` the species' own.
     */
    void add_kinetic_energy_density_part(std::vector<Real>& d_matrix,
                                         const SpeciesOneCenterContext& context,
                                         const LmChannels& all_electron_potential_lm,
                                         const LmChannels& pseudo_potential_lm) const {
        const PawPseudopotential& paw = *context.pseudopotential;
        const int mesh_size = paw.mesh_size;
        const int number_of_channels = context.expansion.size();
        const int number_of_lm = static_cast<int>(all_electron_potential_lm.size());

        std::vector<Real> integrand(static_cast<std::size_t>(mesh_size));
        for (int first = 0; first < number_of_channels; first++) {
            for (int second = 0; second < number_of_channels; second++) {
                const int radial_first = context.expansion.radial_channel[first];
                const int radial_second = context.expansion.radial_channel[second];
                Real accumulated = 0.0;
                for (int lm = 0; lm < number_of_lm; lm++) {
                    const Real gaunt_coefficient =
                        context.gaunt.coefficients[lm][context.expansion.lm_index[first]]
                                                  [context.expansion.lm_index[second]];
                    if (gaunt_coefficient == 0.0)
                        continue;
                    const int degree = angular_momentum_of_lm(lm);
                    const Real weight = 0.5 * gaunt_coefficient;
                    const std::vector<Real>& all_electron_pair =
                        pair_functions_.all_electron(radial_first, radial_second, degree);
                    const std::vector<Real>& pseudo_pair =
                        pair_functions_.pseudo(radial_first, radial_second, degree);
                    for (int point = 0; point < mesh_size; point++) {
                        integrand[point] =
                            weight *
                            (all_electron_pair[point] * all_electron_potential_lm[lm][point] -
                             pseudo_pair[point] * pseudo_potential_lm[lm][point]);
                    }
                    accumulated += cumulative_integral(
                        integrand, paw.radial_grid_derivative, mesh_size)[mesh_size - 1];
                }
                d_matrix[static_cast<std::size_t>(first) * number_of_channels + second] +=
                    accumulated;
            }
        }
    }

  private:
    PawCoreKineticEnergyDensity core_kinetic_energy_density_;
    OneCenterKineticEnergyDensityPairFunctions pair_functions_;
    std::vector<Real> all_electron_core_density_;
    std::vector<Real> pseudo_core_density_;
    Real core_exchange_correlation_energy_{0.0};
};

} // namespace paw_one_center
} // namespace q3
