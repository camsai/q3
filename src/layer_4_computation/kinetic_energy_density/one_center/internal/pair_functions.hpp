#pragma once

/**
 * OneCenterKineticEnergyDensityPairFunctions — the radial functions the
 * kinetic energy density of an atom's sphere is built from: one per pair of
 * partial-wave channels and product degree L, all-electron and pseudo.
 *
 * With φ_a = R_a Y_a stored as u_a = r R_a, and s_a = u_a' − u_a/r
 * (radial_function_slope()),
 *
 *     r² ∇φ_a·∇φ_b = Σ_LM G^LM_ab Y_LM p^L_ab(r),
 *     p^L_ab(r)     = s_a s_b + A^L_ab u_a u_b / r²,
 *     A^L_ab        = ½ [l_a(l_a+1) + l_b(l_b+1) − L(L+1)],
 *
 * the angular factor of the second term coming from the Laplacian of a product
 * on the sphere (OneCenterValenceKineticEnergyDensities states it). The
 * valence τ sums them weighted by ½ ρ_ab G^LM_ab, and the τ part of D_ab
 * integrates them against ∂e/∂τ projected on Y_LM; both read this one table,
 * built once per species, so the two cannot drift apart.
 *
 * Kept for every L up to 2 l_max, including the L a pair's Gaunt coefficients
 * leave out: a caller skips those by their zero coefficient, as it skips them
 * for the density.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/math/differentiation/radial_function_slope.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"

namespace q3 {
namespace paw_one_center {

/// p^L_ab(r) of one species' partial waves, all-electron and pseudo.
class OneCenterKineticEnergyDensityPairFunctions {
  public:
    /// For the partial waves of `pseudopotential`, on its radial mesh.
    explicit OneCenterKineticEnergyDensityPairFunctions(const PawPseudopotential& pseudopotential)
        : number_of_radial_channels_(pseudopotential.number_of_projectors)
        , number_of_degrees_(2 * maximum_partial_wave_angular_momentum(pseudopotential) + 1)
        , number_of_lm_(density_lm_count(pseudopotential))
        , mesh_size_(pseudopotential.mesh_size) {
        const std::vector<std::vector<Real>> all_electron_slopes =
            slopes_of(pseudopotential.partial_waves_all_electron, pseudopotential);
        const std::vector<std::vector<Real>> pseudo_slopes =
            slopes_of(pseudopotential.partial_waves_pseudo, pseudopotential);
        std::vector<Real> inverse_radius_squared(static_cast<std::size_t>(mesh_size_));
        for (int point = 0; point < mesh_size_; point++) {
            const Real radius = pseudopotential.radial_grid[point];
            inverse_radius_squared[point] = 1.0 / (radius * radius);
        }

        const std::size_t number_of_functions = static_cast<std::size_t>(
            number_of_radial_channels_ * number_of_radial_channels_ * number_of_degrees_);
        all_electron_.resize(number_of_functions);
        pseudo_.resize(number_of_functions);
        for (int first = 0; first < number_of_radial_channels_; first++) {
            for (int second = 0; second < number_of_radial_channels_; second++) {
                const int angular_momentum_first =
                    pseudopotential.partial_waves_pseudo[first].angular_momentum;
                const int angular_momentum_second =
                    pseudopotential.partial_waves_pseudo[second].angular_momentum;
                const Real angular_momentum_eigenvalue_sum =
                    static_cast<Real>(angular_momentum_first * (angular_momentum_first + 1) +
                                      angular_momentum_second * (angular_momentum_second + 1));
                for (int degree = 0; degree < number_of_degrees_; degree++) {
                    const Real tangential_coefficient =
                        0.5 * (angular_momentum_eigenvalue_sum -
                               static_cast<Real>(degree * (degree + 1)));
                    const std::size_t entry = index(first, second, degree);
                    all_electron_[entry] = pair_function(
                        all_electron_slopes[first],
                        all_electron_slopes[second],
                        pseudopotential.partial_waves_all_electron[first].radial_values,
                        pseudopotential.partial_waves_all_electron[second].radial_values,
                        tangential_coefficient,
                        inverse_radius_squared);
                    pseudo_[entry] =
                        pair_function(pseudo_slopes[first],
                                      pseudo_slopes[second],
                                      pseudopotential.partial_waves_pseudo[first].radial_values,
                                      pseudopotential.partial_waves_pseudo[second].radial_values,
                                      tangential_coefficient,
                                      inverse_radius_squared);
                }
            }
        }
    }

    /// p^L_ab of the all-electron partial waves of radial channels a and b, [radial point].
    [[nodiscard]] const std::vector<Real>& all_electron(int first, int second, int degree) const {
        return all_electron_[index(first, second, degree)];
    }

    /// p^L_ab of the pseudo partial waves of radial channels a and b, [radial point].
    [[nodiscard]] const std::vector<Real>& pseudo(int first, int second, int degree) const {
        return pseudo_[index(first, second, degree)];
    }

    /// The LM channels a τ built from these has: those of the density, (2 l_max + 1)².
    [[nodiscard]] int number_of_lm() const {
        return number_of_lm_;
    }

    /// Number of radial points.
    [[nodiscard]] int mesh_size() const {
        return mesh_size_;
    }

  private:
    /// s = u' − u/r of every radial channel of `partial_waves`.
    [[nodiscard]] static std::vector<std::vector<Real>>
    slopes_of(const std::vector<PartialWave>& partial_waves,
              const PawPseudopotential& pseudopotential) {
        std::vector<std::vector<Real>> slopes;
        slopes.reserve(static_cast<std::size_t>(pseudopotential.number_of_projectors));
        for (int channel = 0; channel < pseudopotential.number_of_projectors; channel++) {
            slopes.push_back(radial_function_slope(partial_waves[channel].radial_values,
                                                   pseudopotential.radial_grid,
                                                   pseudopotential.radial_grid_derivative,
                                                   pseudopotential.mesh_size));
        }
        return slopes;
    }

    /// s_a s_b + A u_a u_b / r² on the whole mesh.
    [[nodiscard]] std::vector<Real>
    pair_function(const std::vector<Real>& slope_first,
                  const std::vector<Real>& slope_second,
                  const std::vector<Real>& radial_first,
                  const std::vector<Real>& radial_second,
                  Real tangential_coefficient,
                  const std::vector<Real>& inverse_radius_squared) const {
        std::vector<Real> values(static_cast<std::size_t>(mesh_size_));
        for (int point = 0; point < mesh_size_; point++) {
            values[point] = slope_first[point] * slope_second[point] +
                            tangential_coefficient * radial_first[point] * radial_second[point] *
                                inverse_radius_squared[point];
        }
        return values;
    }

    /// Where p^L_ab is kept: [(a · channels + b) · degrees + L].
    [[nodiscard]] std::size_t index(int first, int second, int degree) const {
        return (static_cast<std::size_t>(first) *
                    static_cast<std::size_t>(number_of_radial_channels_) +
                static_cast<std::size_t>(second)) *
                   static_cast<std::size_t>(number_of_degrees_) +
               static_cast<std::size_t>(degree);
    }

    int number_of_radial_channels_;
    int number_of_degrees_;
    int number_of_lm_;
    int mesh_size_;
    std::vector<std::vector<Real>> all_electron_;
    std::vector<std::vector<Real>> pseudo_;
};

} // namespace paw_one_center
} // namespace q3
