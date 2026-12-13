#pragma once

/**
 * MetaGGAOneCenterBlock — one block of radial points of an atom's sphere, on
 * which a functional of τ is evaluated in a single call.
 *
 * A branch walks its radial mesh in blocks of `radial_block_size` points, each
 * with every direction of the angular quadrature, so that the functional is
 * called on a few thousand points at a time rather than once per radius or
 * once for the whole sphere. For each block, in this order:
 *
 *   assemble()  the functional's inputs from the branch's radial functions:
 *               ρ_σ, τ_σ and the gradient products ∇ρ_a·∇ρ_b, with ∇ρ_σ kept;
 *   evaluate()  the functional on them;
 *   project()   its outputs back onto the radial grid: the energy at each
 *               radius, ∂e/∂ρ_σ and ∂e/∂τ_σ on Y_lm, and the by-parts weights
 *               of the gradient term from the field conjugate to ∇δρ_σ.
 *
 * The conjugate field is built from the pairs the functional states rather
 * than from fixed spin channels, which is what lets one block serve both spin
 * modes. The arrays are kept between blocks, so a branch allocates them once.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_evaluation.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_fields.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/gradient.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"

namespace q3 {
namespace paw_one_center {

/// The functional's arrays for one block of radial points, and scratch reused across blocks.
class MetaGGAOneCenterBlock {
  public:
    /// Radial points handed to the functional in one call.
    static constexpr int radial_block_size = 128;

    /// Scratch for blocks of the species of `context`, with that many spin and lm channels.
    MetaGGAOneCenterBlock(const SpeciesOneCenterContext& context,
                          int number_of_spin_channels,
                          int number_of_lm) {
        const std::size_t spin_channels = static_cast<std::size_t>(number_of_spin_channels);
        const std::size_t number_of_angles = context.angular_grid.size();
        gradients_.resize(static_cast<std::size_t>(radial_block_size) * spin_channels);
        conjugate_radial_.assign(spin_channels, std::vector<Real>(number_of_angles, 0.0));
        conjugate_tangential_.assign(
            spin_channels, std::vector<std::array<Real, 3>>(number_of_angles, {0.0, 0.0, 0.0}));
        values_at_radius_.resize(static_cast<std::size_t>(number_of_lm));
        derivatives_at_radius_.resize(static_cast<std::size_t>(number_of_lm));
    }

    /**
     * The functional's inputs on the `block_points` radial points from
     * `block_start`: ρ_σ, τ_σ and the gradient products ∇ρ_a·∇ρ_b at every
     * direction, in the layout PointwiseMetaGGAExchangeCorrelation states, and
     * ∇ρ_σ kept beside them.
     */
    void assemble(const SpeciesOneCenterContext& context,
                  const MetaGGAOneCenterBranchFields& fields,
                  int block_start,
                  int block_points) {
        const std::vector<Real>& radial_grid = context.pseudopotential->radial_grid;
        const int number_of_spin_channels = static_cast<int>(fields.channel_values.size());
        const int number_of_lm = static_cast<int>(fields.channel_values[0].size());
        const int number_of_angles = static_cast<int>(context.angular_grid.size());
        const std::size_t spin_channels = static_cast<std::size_t>(number_of_spin_channels);
        const std::size_t number_of_pairs =
            PointwiseMetaGGAExchangeCorrelation::number_of_gradient_products(
                number_of_spin_channels);
        const std::size_t points =
            static_cast<std::size_t>(block_points) * static_cast<std::size_t>(number_of_angles);
        density_.assign(points * spin_channels, 0.0);
        gradient_products_.assign(points * number_of_pairs, 0.0);
        kinetic_energy_density_.assign(points * spin_channels, 0.0);

        for (int block_point = 0; block_point < block_points; block_point++) {
            const int point = block_start + block_point;
            const Real radius = radial_grid[point];
            const Real inverse_radius_squared = 1.0 / (radius * radius);
            const std::size_t first_angle_index =
                static_cast<std::size_t>(block_point) * static_cast<std::size_t>(number_of_angles);
            for (int spin = 0; spin < number_of_spin_channels; spin++) {
                for (int lm = 0; lm < number_of_lm; lm++) {
                    values_at_radius_[lm] = fields.channel_values[spin][lm][point];
                    derivatives_at_radius_[lm] = fields.channel_derivatives[spin][lm][point];
                }
                gradients_[static_cast<std::size_t>(block_point) * spin_channels + spin] =
                    build_gradient_at_radius(values_at_radius_,
                                             derivatives_at_radius_,
                                             radius,
                                             context.harmonics,
                                             context.harmonic_gradients);
                const LmChannels& valence_kinetic_energy_density =
                    *fields.valence_kinetic_energy_density[spin];
                for (int angle = 0; angle < number_of_angles; angle++) {
                    Real density_value = 0.0;
                    Real kinetic_energy_density_value = 0.0;
                    for (int lm = 0; lm < number_of_lm; lm++) {
                        density_value += values_at_radius_[lm] * context.harmonics[angle][lm];
                        kinetic_energy_density_value += valence_kinetic_energy_density[lm][point] *
                                                        context.harmonics[angle][lm];
                    }
                    const std::size_t index = (first_angle_index + angle) * spin_channels + spin;
                    density_[index] = density_value;
                    kinetic_energy_density_[index] =
                        kinetic_energy_density_value * inverse_radius_squared +
                        fields.core_kinetic_energy_density_share[point];
                }
            }
            std::size_t pair = 0;
            for (int first = 0; first < number_of_spin_channels; first++) {
                for (int second = first; second < number_of_spin_channels; second++) {
                    const GradientAtRadius& first_gradient =
                        gradients_[static_cast<std::size_t>(block_point) * spin_channels + first];
                    const GradientAtRadius& second_gradient =
                        gradients_[static_cast<std::size_t>(block_point) * spin_channels + second];
                    for (int angle = 0; angle < number_of_angles; angle++) {
                        gradient_products_[(first_angle_index + angle) * number_of_pairs + pair] =
                            gradient_dot_product(first_gradient, second_gradient, angle);
                    }
                    pair++;
                }
            }
        }
    }

    /// Evaluate `functional` on the points assembled last.
    void evaluate(const PointwiseMetaGGAExchangeCorrelation& functional) {
        functional.compute(density_,
                           gradient_products_,
                           kinetic_energy_density_,
                           energy_density_,
                           density_derivative_,
                           gradient_product_derivative_,
                           kinetic_energy_density_derivative_);
    }

    /**
     * The functional's outputs on the block evaluated last, back onto the
     * radial grid: the energy at each radius into `radial_energy`, and into
     * `branch`, per spin channel, ∂e/∂ρ_σ and ∂e/∂τ_σ projected on Y_lm with
     * the by-parts weights of the gradient term.
     */
    void project(const SpeciesOneCenterContext& context,
                 int block_start,
                 int block_points,
                 std::vector<Real>& radial_energy,
                 MetaGGAOneCenterBranchEvaluation& branch) {
        const std::vector<Real>& radial_grid = context.pseudopotential->radial_grid;
        const int number_of_spin_channels =
            static_cast<int>(branch.exchange_correlation_potential_lm.size());
        const int number_of_lm =
            static_cast<int>(branch.exchange_correlation_potential_lm[0].size());
        const int number_of_angles = static_cast<int>(context.angular_grid.size());
        const std::size_t spin_channels = static_cast<std::size_t>(number_of_spin_channels);
        const std::size_t number_of_pairs =
            PointwiseMetaGGAExchangeCorrelation::number_of_gradient_products(
                number_of_spin_channels);

        for (int block_point = 0; block_point < block_points; block_point++) {
            const int point = block_start + block_point;
            const Real radius = radial_grid[point];
            const std::size_t first_angle_index =
                static_cast<std::size_t>(block_point) * static_cast<std::size_t>(number_of_angles);

            // e is per unit volume; the r² is the volume element's.
            Real energy_at_radius = 0.0;
            for (int angle = 0; angle < number_of_angles; angle++) {
                energy_at_radius +=
                    context.angular_grid[angle].weight * energy_density_[first_angle_index + angle];
            }
            radial_energy[point] = energy_at_radius * radius * radius;

            /**
             * The field conjugate to ∇δρ_σ at every direction, radial and
             * tangential parts: each pair (a, b) gives ∂e/∂(∇ρ_a·∇ρ_b) ∇ρ_b
             * to channel a and the same times ∇ρ_a to channel b, which for
             * a = b is the familiar 2 v_σ ∇ρ.
             */
            for (std::size_t spin = 0; spin < spin_channels; spin++) {
                std::fill(conjugate_radial_[spin].begin(), conjugate_radial_[spin].end(), 0.0);
                std::fill(conjugate_tangential_[spin].begin(),
                          conjugate_tangential_[spin].end(),
                          std::array<Real, 3>{0.0, 0.0, 0.0});
            }
            std::size_t pair = 0;
            for (int first = 0; first < number_of_spin_channels; first++) {
                for (int second = first; second < number_of_spin_channels; second++) {
                    const GradientAtRadius& first_gradient =
                        gradients_[static_cast<std::size_t>(block_point) * spin_channels + first];
                    const GradientAtRadius& second_gradient =
                        gradients_[static_cast<std::size_t>(block_point) * spin_channels + second];
                    for (int angle = 0; angle < number_of_angles; angle++) {
                        const Real pair_derivative =
                            gradient_product_derivative_[(first_angle_index + angle) *
                                                             number_of_pairs +
                                                         pair];
                        conjugate_radial_[first][angle] +=
                            pair_derivative * second_gradient.radial_component[angle];
                        conjugate_radial_[second][angle] +=
                            pair_derivative * first_gradient.radial_component[angle];
                        for (int axis = 0; axis < 3; axis++) {
                            conjugate_tangential_[first][angle][axis] +=
                                pair_derivative * second_gradient.tangential[angle][axis];
                            conjugate_tangential_[second][angle][axis] +=
                                pair_derivative * first_gradient.tangential[angle][axis];
                        }
                    }
                    pair++;
                }
            }

            for (int spin = 0; spin < number_of_spin_channels; spin++) {
                for (int lm = 0; lm < number_of_lm; lm++) {
                    Real local = 0.0;
                    Real radial_weight = 0.0;
                    Real angular_weight = 0.0;
                    Real kinetic_energy_density_potential = 0.0;
                    for (int angle = 0; angle < number_of_angles; angle++) {
                        const Real weight = context.angular_grid[angle].weight;
                        const Real harmonic = context.harmonics[angle][lm];
                        const std::size_t index =
                            (first_angle_index + angle) * spin_channels + spin;
                        local += weight * density_derivative_[index] * harmonic;
                        kinetic_energy_density_potential +=
                            weight * kinetic_energy_density_derivative_[index] * harmonic;
                        radial_weight += weight * conjugate_radial_[spin][angle] * harmonic;
                        Real tangential_dot = 0.0;
                        for (int axis = 0; axis < 3; axis++) {
                            tangential_dot += conjugate_tangential_[spin][angle][axis] *
                                              context.harmonic_gradients[angle][lm][axis];
                        }
                        /**
                         * The same r-bookkeeping as the GGA routines of
                         * energy.hpp: the stored tangential field carries 1/r
                         * and the perturbation's own another, against r² from
                         * the volume element, so the weight paired with g_lm
                         * under ∫dr is r·S_lm.
                         */
                        angular_weight += weight * tangential_dot * radius;
                    }
                    branch.exchange_correlation_potential_lm[spin][lm][point] = local;
                    branch.gradient_radial_weight_lm[spin][lm][point] = radial_weight;
                    branch.gradient_angular_weight_lm[spin][lm][point] = angular_weight;
                    branch.kinetic_energy_density_potential_lm[spin][lm][point] =
                        kinetic_energy_density_potential;
                }
            }
        }
    }

  private:
    std::vector<Real> density_;
    std::vector<Real> gradient_products_;
    std::vector<Real> kinetic_energy_density_;
    std::vector<Real> energy_density_;
    std::vector<Real> density_derivative_;
    std::vector<Real> gradient_product_derivative_;
    std::vector<Real> kinetic_energy_density_derivative_;
    /// ∇ρ_σ at every point of the block, [block point × spin], kept for the by-parts weights.
    std::vector<GradientAtRadius> gradients_;
    /// The field conjugate to ∇δρ_σ at one radius, [spin][angle].
    std::vector<std::vector<Real>> conjugate_radial_;
    std::vector<std::vector<std::array<Real, 3>>> conjugate_tangential_;
    /// f_lm and df_lm/dr of one spin channel at one radius.
    std::vector<Real> values_at_radius_;
    std::vector<Real> derivatives_at_radius_;
};

} // namespace paw_one_center
} // namespace q3
