#pragma once

/**
 * PlanewaveVonWeizsaeckerKineticEnergyDensity — τ_W = |∇ρ|²/(8ρ), the least
 * kinetic energy density any orbitals with density ρ can have.
 *
 * Every τ built from orbitals satisfies τ ≥ τ_W, and meta-GGAs are written for
 * that range, so τ_W is what keeps an estimated or adjusted τ physical: the
 * starting estimate adds it to the Thomas-Fermi term, and the orbital τ moves
 * it from the orbitals' density to the one a functional sees. Its derivatives,
 *
 *     ∂τ_W/∂ρ = −|∇ρ|²/(8ρ²),        ∂τ_W/∂(∇ρ) = ∇ρ/(4ρ),
 *
 * are what a τ shifted by τ_W pushes back onto ρ and ∇ρ.
 *
 * Below math::tolerances::minimum_electron_density a density is numerical noise:
 * τ_W is held finite there by flooring ρ, and so no longer depends on ρ.
 *
 * The point-by-point formulas are static; values() evaluates τ_W over a density
 * on the plane-wave density grid, taking ∇ρ in reciprocal space.
 */

#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>

#include "layer_0_core/math/tolerances.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/density_gradient_operator.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

/// |∇ρ|²/(8ρ) at a point and over a density on the plane-wave grid, with its derivatives.
class PlanewaveVonWeizsaeckerKineticEnergyDensity {
  public:
    /// τ_W over densities on the density grid of `basis`; both are borrowed.
    PlanewaveVonWeizsaeckerKineticEnergyDensity(const PlanewaveBasis& basis,
                                                const Crystal& crystal_structure)
        : basis_(basis), gradient_operator_(basis, crystal_structure) {}

    /// |∇ρ|²/(8ρ) from ρ and |∇ρ|² at one point.
    [[nodiscard]] static Real value(Real density, Real gradient_squared) {
        return gradient_squared /
               (8.0 * std::max(density, math::tolerances::minimum_electron_density));
    }

    /// ∂τ_W/∂ρ = −|∇ρ|²/(8ρ²) at one point; zero below the density floor.
    [[nodiscard]] static Real density_derivative(Real density, Real gradient_squared) {
        if (density <= math::tolerances::minimum_electron_density) {
            return 0.0;
        }
        const Real inverse_density = 1.0 / density;
        return -0.125 * gradient_squared * inverse_density * inverse_density;
    }

    /// 1/(4ρ), with the density floored: ∂τ_W/∂(∇ρ) is ∇ρ times this.
    [[nodiscard]] static Real gradient_derivative_factor(Real density) {
        return 0.25 / std::max(density, math::tolerances::minimum_electron_density);
    }

    /// τ_W of each channel of `density_by_spin`, [spin][grid point], in Hartree per bohr³.
    [[nodiscard]] std::vector<std::vector<Real>>
    values(const std::vector<std::vector<Real>>& density_by_spin) const {
        std::vector<std::vector<Real>> result(density_by_spin.size());
        for (std::size_t spin = 0; spin < density_by_spin.size(); ++spin) {
            const std::vector<Real>& density = density_by_spin[spin];
            std::vector<Complex> density_g;
            basis_.rho_r_to_compact_g(density, density_g);
            std::vector<Real> gradient_x;
            std::vector<Real> gradient_y;
            std::vector<Real> gradient_z;
            gradient_operator_.compute_density_gradient(
                density_g, gradient_x, gradient_y, gradient_z);
            result[spin].resize(density.size());
            for (std::size_t point = 0; point < density.size(); ++point) {
                const Real gradient_squared = gradient_x[point] * gradient_x[point] +
                                              gradient_y[point] * gradient_y[point] +
                                              gradient_z[point] * gradient_z[point];
                result[spin][point] = value(density[point], gradient_squared);
            }
        }
        return result;
    }

  private:
    const PlanewaveBasis& basis_;
    PlanewaveDensityGradientOperator gradient_operator_;
};

} // namespace q3
