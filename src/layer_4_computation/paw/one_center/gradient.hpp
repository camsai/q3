#pragma once

/**
 * Density gradients on the one-center radial × angular grid.
 *
 * A GGA functional needs σ = |∇n|², and on this grid the gradient separates
 * into a radial and a tangential part:
 *
 *     ∇n = Σ_lm [ f'_lm(r) Y_lm(Ω) r̂  +  (f_lm(r)/r) ∇_Ω Y_lm(Ω) ]
 *
 * with f_lm(r) = u_lm(r)/r² the actual density channel (the stored form is
 * r-weighted). The two pieces are orthogonal, so
 * σ = (∂n/∂r)² + |∇_Ω n|²/r².
 *
 * The angular gradients ∇_Ω Y_lm depend only on direction, so they are
 * tabulated once for the whole grid and reused at every radius.
 *
 * Endpoint care: scalar-relativistic partial waves behave as r^γ with
 * non-integer γ toward the origin, so a radial derivative that assumes
 * polynomial behaviour there is wrong for these datasets specifically. The
 * radial derivative here differentiates in index space on the logarithmic grid
 * (derivative_in_index_space()), where r^γ becomes a smooth exponential, and
 * the gate differentiates the datasets' own partial waves rather than only
 * analytic test functions.
 *
 * The channels and products every one-center evaluation of a gradient builds
 * on are here too, so the GGA routines (energy.hpp) and the meta-GGA ones
 * (atom_terms/meta_gga.hpp) take them from one place: the true density
 * channels with a share of the spherical core, their radial derivatives, and
 * the dot product of two channels' gradients.
 */

#include <array>
#include <cmath>
#include <vector>

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/math/spherical/harmonics.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/paw/one_center/angular_grid.hpp"

namespace q3 {
namespace paw_one_center {

/// The true density channels f_lm(r) = u_lm(r)/r² of r-weighted channels u_lm, [lm][point].
inline std::vector<std::vector<Real>>
true_density_channels(const std::vector<std::vector<Real>>& density_channels,
                      const std::vector<Real>& radial_grid,
                      int mesh_size) {
    int number_of_lm = static_cast<int>(density_channels.size());
    std::vector<std::vector<Real>> channel_values(number_of_lm, std::vector<Real>(mesh_size, 0.0));
    for (int lm = 0; lm < number_of_lm; lm++) {
        for (int point = 0; point < mesh_size; point++) {
            Real radius = radial_grid[point];
            channel_values[lm][point] = density_channels[lm][point] / (radius * radius);
        }
    }
    return channel_values;
}

/**
 * Add `share` of a spherical core density ρ_c(r), given on the whole radial
 * mesh, to the L = 0 true density channel: f_00 += share · ρ_c · √(4π), the
 * √(4π) being 1/Y_00. The core is spherical, so it enters no other channel.
 */
inline void add_spherical_core_share(std::vector<std::vector<Real>>& channel_values,
                                     const std::vector<Real>& core_density,
                                     Real share,
                                     int mesh_size) {
    const Real inverse_y00 = std::sqrt(constants::four_pi);
    for (int point = 0; point < mesh_size; point++)
        channel_values[0][point] += share * core_density[point] * inverse_y00;
}

/// df_lm/dr of every channel, [lm][point], each taken in index space (derivative_in_index_space()).
inline std::vector<std::vector<Real>>
radial_derivatives_of_channels(const std::vector<std::vector<Real>>& channel_values,
                               const std::vector<Real>& radial_grid_derivative,
                               int mesh_size) {
    int number_of_lm = static_cast<int>(channel_values.size());
    std::vector<std::vector<Real>> channel_derivatives(number_of_lm);
    for (int lm = 0; lm < number_of_lm; lm++)
        channel_derivatives[lm] =
            derivative_in_index_space(channel_values[lm], radial_grid_derivative, mesh_size);
    return channel_derivatives;
}

/**
 * Tangential gradients ∇_Ω Y_lm at every angular grid point, [point][lm][xyz].
 *
 * Obtained by differentiating Y_lm along the unit sphere: perturbing the
 * direction and renormalizing projects out the radial component
 * automatically, which is exactly the tangential derivative wanted here.
 */
inline std::vector<std::vector<std::array<Real, 3>>>
tabulate_harmonic_gradients(const std::vector<AngularPoint>& angular_grid, int number_of_lm) {
    int maximum_angular_momentum = 0;
    while ((maximum_angular_momentum + 1) * (maximum_angular_momentum + 1) < number_of_lm)
        maximum_angular_momentum++;

    constexpr Real step = 1e-5;
    std::vector<std::vector<std::array<Real, 3>>> gradients(
        angular_grid.size(), std::vector<std::array<Real, 3>>(number_of_lm, {0.0, 0.0, 0.0}));

    for (size_t point = 0; point < angular_grid.size(); point++) {
        std::array<Real, 3> direction{
            angular_grid[point].x, angular_grid[point].y, angular_grid[point].z};
        for (int axis = 0; axis < 3; axis++) {
            std::array<Real, 3> plus = direction;
            std::array<Real, 3> minus = direction;
            plus[axis] += step;
            minus[axis] -= step;
            Real plus_norm = std::sqrt(plus[0] * plus[0] + plus[1] * plus[1] + plus[2] * plus[2]);
            Real minus_norm =
                std::sqrt(minus[0] * minus[0] + minus[1] * minus[1] + minus[2] * minus[2]);
            Vector3D plus_direction{plus[0] / plus_norm, plus[1] / plus_norm, plus[2] / plus_norm};
            Vector3D minus_direction{
                minus[0] / minus_norm, minus[1] / minus_norm, minus[2] / minus_norm};

            for (int degree = 0; degree <= maximum_angular_momentum; degree++) {
                for (int order : harmonic_order_sequence(degree)) {
                    int lm = harmonic_combined_degree_order_index(degree, order);
                    if (lm >= number_of_lm)
                        continue;
                    Real value_plus =
                        compute_real_spherical_harmonic(degree, order, plus_direction);
                    Real value_minus =
                        compute_real_spherical_harmonic(degree, order, minus_direction);
                    gradients[point][lm][axis] = (value_plus - value_minus) / (2.0 * step);
                }
            }
        }
    }
    return gradients;
}

/// ∇n at one radius, for every angular point: radial part, tangential part, σ.
struct GradientAtRadius {
    std::vector<Real> radial_component;          ///< ∂n/∂r per angle
    std::vector<std::array<Real, 3>> tangential; ///< ∇_Ω n / r per angle
    std::vector<Real> gradient_squared;          ///< σ = |∇n|² per angle
};

/**
 * Assemble ∇n and σ at one radius from the density channels and their radial
 * derivatives.
 *
 * @param channel_values      f_lm(r) — the true density channels, not r-weighted
 * @param channel_derivatives f'_lm(r)
 */
inline GradientAtRadius
build_gradient_at_radius(const std::vector<Real>& channel_values,
                         const std::vector<Real>& channel_derivatives,
                         Real radius,
                         const std::vector<std::vector<Real>>& harmonics,
                         const std::vector<std::vector<std::array<Real, 3>>>& harmonic_gradients) {
    int number_of_angles = static_cast<int>(harmonics.size());
    int number_of_lm = static_cast<int>(channel_values.size());

    GradientAtRadius result;
    result.radial_component.assign(number_of_angles, 0.0);
    result.tangential.assign(number_of_angles, {0.0, 0.0, 0.0});
    result.gradient_squared.assign(number_of_angles, 0.0);

    Real inverse_radius = 1.0 / radius;
    for (int angle = 0; angle < number_of_angles; angle++) {
        Real radial = 0.0;
        std::array<Real, 3> tangential{0.0, 0.0, 0.0};
        for (int lm = 0; lm < number_of_lm; lm++) {
            radial += channel_derivatives[lm] * harmonics[angle][lm];
            for (int axis = 0; axis < 3; axis++)
                tangential[axis] += channel_values[lm] * harmonic_gradients[angle][lm][axis];
        }
        for (int axis = 0; axis < 3; axis++)
            tangential[axis] *= inverse_radius;

        result.radial_component[angle] = radial;
        result.tangential[angle] = tangential;
        result.gradient_squared[angle] = radial * radial + tangential[0] * tangential[0] +
                                         tangential[1] * tangential[1] +
                                         tangential[2] * tangential[2];
    }
    return result;
}

/// ∇ρ_a · ∇ρ_b in one direction, from two channels' radial and tangential parts.
inline Real
gradient_dot_product(const GradientAtRadius& first, const GradientAtRadius& second, int angle) {
    Real product = first.radial_component[angle] * second.radial_component[angle];
    for (int axis = 0; axis < 3; axis++)
        product += first.tangential[angle][axis] * second.tangential[angle][axis];
    return product;
}

} // namespace paw_one_center
} // namespace q3
