#pragma once

/**
 * OneCenterValenceKineticEnergyDensities — the valence kinetic energy density of one
 * atom's sphere, from its on-site occupancies.
 *
 * The τ counterpart of OneCenterDensities. With φ_i(r) = R_i(r) Y_i(Ω) the
 * partial waves and ρ_ij the occupancies of one spin channel,
 *
 *     τ¹(r)  = ½ Σ_ij ρ_ij ∇φ_i · ∇φ_j      (all-electron)
 *     τ̃¹(r)  = ½ Σ_ij ρ_ij ∇φ̃_i · ∇φ̃_j      (pseudo)
 *
 * (Sun, Marsman, Csonka, Ruzsinszky, Hao, Kim, Kresse & Perdew, Phys. Rev. B
 * 84, 035117 (2011)). The pseudo side has no counterpart of the
 * compensation charge: that charge exists to give the pseudo density the
 * multipole moments of the all-electron one, and τ enters no electrostatics.
 *
 * The gradient of a partial wave has a radial and a tangential part,
 * ∇φ = R' Y r̂ + (R/r) ∇_Ω Y, which are orthogonal, so
 *
 *     ∇φ_i · ∇φ_j = R_i' R_j' Y_i Y_j + (R_i R_j / r²) ∇_Ω Y_i · ∇_Ω Y_j.
 *
 * Both angular factors expand in the harmonics the density already uses. The
 * first is the Gaunt series Y_i Y_j = Σ_LM G^LM_ij Y_LM. The second follows
 * from the Laplacian of a product on the sphere, with Δ_Ω Y_l = −l(l+1) Y_l:
 *
 *     ∇_Ω Y_i · ∇_Ω Y_j = ½ [Δ_Ω(Y_i Y_j) − Y_i Δ_Ω Y_j − Y_j Δ_Ω Y_i]
 *                       = ½ Σ_LM G^LM_ij [l_i(l_i+1) + l_j(l_j+1) − L(L+1)] Y_LM,
 *
 * so no derivative of a harmonic is taken, and τ has exactly the LM channels
 * the density has.
 *
 * Stored r-weighted like the density channels, r² τ_LM(r), with the partial
 * waves as the dataset gives them, u = r·φ: r² R_i' R_j' = s_i s_j with
 * s = u' − u/r, and r² (R_i R_j / r²) = u_i u_j / r². Those radial pieces,
 * combined per pair and per L, are the species' pair functions
 * (OneCenterKineticEnergyDensityPairFunctions), built once and shared with
 * the τ part of D_ij. In the Hartree convention τ = ½ Σ |∇φ|², the one Q3's
 * τ is in everywhere.
 *
 * Pure over dataset and occupancies, like the densities: no basis, crystal or
 * iterator appears.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/math/spherical/coefficients.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/kinetic_energy_density/one_center/internal/pair_functions.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"

namespace q3 {
namespace paw_one_center {

/// r² τ_LM(r) of one atom and one spin channel, all-electron and pseudo.
class OneCenterValenceKineticEnergyDensities {
  public:
    /**
     * From the occupancies of channel `spin`, with the species' pair
     * functions. `gaunt` holds coefficients[lm_product][lm_i][lm_j] = ∫ Y Y Y
     * dΩ, as for the densities.
     */
    OneCenterValenceKineticEnergyDensities(
        const OneCenterKineticEnergyDensityPairFunctions& pair_functions,
        const ChannelExpansion& expansion,
        const OnSiteOccupancies& occupancies,
        const GauntCoefficientTable& gaunt,
        int spin)
        : number_of_lm_(pair_functions.number_of_lm())
        , mesh_size_(pair_functions.mesh_size())
        , all_electron_(static_cast<std::size_t>(number_of_lm_),
                        std::vector<Real>(static_cast<std::size_t>(mesh_size_), 0.0))
        , pseudo_(static_cast<std::size_t>(number_of_lm_),
                  std::vector<Real>(static_cast<std::size_t>(mesh_size_), 0.0)) {
        const int number_of_channels = expansion.size();
        for (int first = 0; first < number_of_channels; first++) {
            for (int second = 0; second < number_of_channels; second++) {
                const Real occupancy = occupancies.at(spin, first, second);
                if (occupancy == 0.0)
                    continue;
                const int radial_first = expansion.radial_channel[first];
                const int radial_second = expansion.radial_channel[second];
                for (int lm = 0; lm < number_of_lm_; lm++) {
                    const Real gaunt_coefficient = gaunt.coefficients[lm][expansion.lm_index[first]]
                                                                     [expansion.lm_index[second]];
                    if (gaunt_coefficient == 0.0)
                        continue;
                    const int degree = angular_momentum_of_lm(lm);
                    // ½ ρ_ij G, the ½ of τ = ½ Σ |∇φ|².
                    const Real weight = 0.5 * occupancy * gaunt_coefficient;
                    const std::vector<Real>& all_electron_pair =
                        pair_functions.all_electron(radial_first, radial_second, degree);
                    const std::vector<Real>& pseudo_pair =
                        pair_functions.pseudo(radial_first, radial_second, degree);
                    for (int point = 0; point < mesh_size_; point++) {
                        all_electron_[lm][point] += weight * all_electron_pair[point];
                        pseudo_[lm][point] += weight * pseudo_pair[point];
                    }
                }
            }
        }
    }

    /// r² τ¹_LM(r), [lm][radial point].
    [[nodiscard]] const std::vector<std::vector<Real>>& all_electron() const {
        return all_electron_;
    }

    /// r² τ̃¹_LM(r), [lm][radial point].
    [[nodiscard]] const std::vector<std::vector<Real>>& pseudo() const {
        return pseudo_;
    }

    /// Number of LM channels: those of the density, (2 l_max + 1)².
    [[nodiscard]] int number_of_lm() const {
        return number_of_lm_;
    }

    /// Number of radial points.
    [[nodiscard]] int mesh_size() const {
        return mesh_size_;
    }

  private:
    int number_of_lm_;
    int mesh_size_;
    std::vector<std::vector<Real>> all_electron_;
    std::vector<std::vector<Real>> pseudo_;
};

} // namespace paw_one_center
} // namespace q3
