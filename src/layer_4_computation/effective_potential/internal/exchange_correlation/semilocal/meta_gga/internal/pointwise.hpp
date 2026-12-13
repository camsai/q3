#pragma once

/**
 * PointwiseMetaGGAExchangeCorrelation — a meta-GGA evaluated at independent points.
 *
 * The counterpart of PointwiseExchangeCorrelation for a functional that reads
 * the kinetic energy density: the energy density and its derivatives at a point
 * depend on ρ, ∇ρ and τ at that point alone, so the same object serves any set
 * of points a receiver can hand it. The plane-wave grid does not need this
 * form (a meta-GGA pulls its fields from the evaluation there); the radial
 * grids of the PAW one-center terms do, since their points carry weights of
 * their own.
 *
 * One call serves both spin modes. The arrays are laid out point by point, the
 * channels (or pairs) of one point adjacent:
 *
 *     density[point · channels + spin]                  ρ_σ
 *     gradient_products[point · pairs + pair]           ∇ρ_a · ∇ρ_b
 *     kinetic_energy_density[point · channels + spin]   τ_σ
 *
 * with the pairs (a, b), a ≤ b, in the order (↑↑), (↑↓), (↓↓) for two
 * channels and the single (00) for one. The outputs follow the same layout:
 *
 *     energy_density[point]                                       e, per unit volume
 *     density_derivative[point · channels + spin]                 ∂e/∂ρ_σ
 *     gradient_product_derivative[point · pairs + pair]           ∂e/∂(∇ρ_a · ∇ρ_b)
 *     kinetic_energy_density_derivative[point · channels + spin]  ∂e/∂τ_σ
 *
 * Units are Q3's runtime ones: energies in Rydberg, lengths in bohr, and τ in
 * the Hartree convention τ = ½ Σ f |∇ψ|², so ∂e/∂τ is in Rydberg per that τ.
 * A negative density is taken as zero.
 *
 * compute() is called from several threads at once, one call per atom (the PAW
 * one-center terms share their atoms out over threads), so an implementation
 * must keep everything a call writes local to it.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// A meta-GGA's energy density and derivatives, point by point.
class PointwiseMetaGGAExchangeCorrelation {
  public:
    virtual ~PointwiseMetaGGAExchangeCorrelation() = default;

    /// The spin mode this functional was built for: 1 or 2.
    [[nodiscard]] virtual int number_of_spin_components() const = 0;

    /// Gradient products per point for `spin_components` channels: 1 or 3.
    [[nodiscard]] static std::size_t number_of_gradient_products(int spin_components) {
        return static_cast<std::size_t>(spin_components) *
               (static_cast<std::size_t>(spin_components) + 1) / 2;
    }

    /**
     * Evaluate the functional at every point of the inputs, which are laid out
     * as the file comment says; the outputs are resized and overwritten.
     */
    virtual void compute(const std::vector<Real>& density,
                         const std::vector<Real>& gradient_products,
                         const std::vector<Real>& kinetic_energy_density,
                         std::vector<Real>& energy_density,
                         std::vector<Real>& density_derivative,
                         std::vector<Real>& gradient_product_derivative,
                         std::vector<Real>& kinetic_energy_density_derivative) const = 0;
};

} // namespace q3
