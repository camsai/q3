#pragma once

/**
 * kinetic_energy_density_residual() — how far the kinetic energy density τ of
 * one set of orbitals is from that of the set before it, as an energy.
 *
 * A functional that reads τ puts v_τ = ∂e/∂τ into the Hamiltonian, and v_τ is
 * built from the τ of the previous diagonalization: τ is not mixed. The density
 * residual says nothing about it, so the cycle needs a second number that is
 * small only when τ has stopped moving. It is
 *
 *     R_τ = ½ Σ_spin ∫ |v_τ(r)| · (Δτ(r))² / τ̄(r) d³r ,
 *
 * with Δτ the change of the orbitals' τ between two consecutive
 * diagonalizations, τ̄ = ½(|τ_new| + |τ_old|) and v_τ the kinetic potential the
 * later orbitals were solved in.
 *
 * Why this metric. The density residual the cycle converges on is second order
 * in the density change (the Hartree energy of Δρ) and is compared with an
 * energy threshold, so the τ residual must be second order in Δτ and an energy
 * too, or the one threshold would mean two different things. The exact
 * second-order term is ½ ∫ (∂v_τ/∂τ) (Δτ)², and the curvature ∂v_τ/∂τ is not
 * something a functional returns. Every meta-GGA reads τ through a ratio to a
 * reference of the same dimension (τ_W/τ, or (τ − τ_W)/τ_uniform), so its
 * curvature is of the order |v_τ|/τ, and that stands in for it here. Written
 * the other way, R_τ is the kinetic-potential energy ∫ |v_τ| τ̄ weighted by the
 * squared relative change of τ. A first-order measure, ∫ |v_τ| |Δτ|, would be
 * the wrong order: at a density residual of 10⁻⁹ Ry the orbitals, and τ with
 * them, are converged to a relative 10⁻⁵ or so, and asking that of a
 * first-order quantity against the same threshold would never be met.
 *
 * The quotient is safe where τ vanishes: (Δτ)² / τ̄ ≤ 2 |Δτ| for any two values,
 * and a point where both are zero contributes nothing.
 *
 * Why the same threshold. R_τ is in Rydberg and of the same order in the
 * distance from self-consistency as the density residual, so it is compared
 * with the same convergence threshold, as the Hubbard occupation residual is.
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/**
 * The residual of a τ that has not been measured yet: before a second set of
 * orbitals, or before any functional returned a v_τ, nothing shows τ to be
 * stationary, so the residual is above every threshold. One value, so that the
 * source, its estimates and the cycle that reads them mean the same thing.
 */
inline constexpr Real unmeasured_kinetic_energy_density_residual = std::numeric_limits<Real>::max();

/**
 * R_τ in Rydberg for `previous_by_spin` and `current_by_spin`, the orbitals' τ
 * of two consecutive diagonalizations, and `kinetic_potential_by_spin`, v_τ in
 * Rydberg per unit of τ, all [spin][grid point]; `point_volume` is the volume
 * of one grid point in bohr³.
 */
[[nodiscard]] inline Real
kinetic_energy_density_residual(const std::vector<std::vector<Real>>& previous_by_spin,
                                const std::vector<std::vector<Real>>& current_by_spin,
                                const std::vector<std::vector<Real>>& kinetic_potential_by_spin,
                                Real point_volume) {
    Real residual = 0.0;
    for (std::size_t spin = 0; spin < kinetic_potential_by_spin.size(); ++spin) {
        const std::vector<Real>& previous = previous_by_spin[spin];
        const std::vector<Real>& current = current_by_spin[spin];
        const std::vector<Real>& kinetic_potential = kinetic_potential_by_spin[spin];
        for (std::size_t point = 0; point < kinetic_potential.size(); ++point) {
            const Real change = current[point] - previous[point];
            const Real mean = 0.5 * (std::abs(current[point]) + std::abs(previous[point]));
            if (mean > 0.0) {
                residual += std::abs(kinetic_potential[point]) * change * change / mean;
            }
        }
    }
    return 0.5 * residual * point_volume;
}

} // namespace q3
