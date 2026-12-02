#pragma once

/**
 * PointwiseExchangeCorrelation — exchange-correlation evaluated one point at a time.
 *
 * The contract LibXC's LDA and GGA families satisfy: the energy density and its
 * derivatives at a point depend on the density (and its gradient) at that point
 * alone. Because each point is independent, the same object serves every
 * representation that can hand it arrays of points -- the plane-wave FFT grid
 * (through ExchangeCorrelationEvaluation::integrate_pointwise) and the radial
 * grids of the PAW one-center terms alike.
 *
 * It is deliberately not the base of every functional. A functional that couples
 * distant points (a machine-learned model reading the whole density) cannot
 * implement these methods; XCFunctional is the base, and XCFunctional::pointwise()
 * is how a consumer that needs this form asks for it.
 *
 * Supports both unpolarized (number_of_spin_components=1) and spin-polarized
 * (number_of_spin_components=2) calculations.
 */

#include <cassert>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/types/init.hpp"

namespace q3 {

/// Exchange-correlation energy density and derivatives, point by point.
class PointwiseExchangeCorrelation {
  public:
    virtual ~PointwiseExchangeCorrelation() = default;

    /// Compute XC potential and energy density (LDA interface, unpolarized).
    virtual void compute(const std::vector<Real>& density,
                         std::vector<Real>& exchange_correlation_potential,
                         std::vector<Real>& exchange_correlation_energy_density) const = 0;

    /**
     * Compute XC potential and energy density (LDA interface, spin-polarized).
     * density_up/density_down are spin-up/spin-down densities.
     * exchange_correlation_potential_up/exchange_correlation_potential_down are the spin-resolved
     * XC potentials. exchange_correlation_energy_density is the XC energy density (per unit volume,
     * evaluated at total density).
     */
    virtual void compute_spin(const std::vector<Real>& density_up,
                              const std::vector<Real>& density_down,
                              std::vector<Real>& exchange_correlation_potential_up,
                              std::vector<Real>& exchange_correlation_potential_down,
                              std::vector<Real>& exchange_correlation_energy_density) const {
        /**
         * This default body is refused rather than reached: a spin-polarized calculation
         * using a functional that did not override compute_spin() would silently
         * produce wrong physics (LDA-unpolarized result for a spin-polarized input).
         */
        throw std::logic_error(
            "compute_spin() not overridden: this exchange-correlation functional has no "
            "spin-polarized form, but the run is spin-polarized. The unpolarized body would "
            "return an unpolarized result for a polarized density -- wrong physics that "
            "converges and prints a plausible number. This was an assert, which a release "
            "build compiles out.");
        (void)density_up;
        (void)density_down;
        (void)exchange_correlation_potential_up;
        (void)exchange_correlation_potential_down;
        (void)exchange_correlation_energy_density;
    }

    /// Whether this is a GGA functional (needs gradients).
    [[nodiscard]] virtual bool requires_density_gradient() const {
        return false;
    }

    /**
     * The spin mode this functional was constructed for: 1 or 2.
     *
     * A LibXC handle is initialized once for a fixed mode and cannot be used in
     * the other — a polarized handle driven through `compute()` misreads the
     * interleaved (ρ↑, ρ↓) array it expects, and returns numbers that are
     * finite, plausible and wrong. Callers that pick between the unpolarized
     * and spin-polarized routines must branch on this rather than on how many
     * densities they happen to hold.
     */
    [[nodiscard]] virtual int number_of_spin_components() const {
        return 1;
    }

    /**
     * Compute XC potential and energy density (GGA interface, unpolarized).
     * gradient_density_squared[i] = |∇ρ|² at grid point i.
     */
    virtual void
    compute_gradient_corrected(const std::vector<Real>& density,
                               const std::vector<Real>& gradient_density_squared,
                               std::vector<Real>& exchange_correlation_potential,
                               std::vector<Real>& gradient_correction_density,
                               std::vector<Real>& exchange_correlation_energy_density) const {
        /**
         * This default body is refused rather than reached: a GGA calculation using a
         * functional that did not override compute_gradient_corrected() would silently fall back
         * to LDA, producing numerically wrong results with no error.
         */
        throw std::logic_error(
            "compute_gradient_corrected() not overridden: this exchange-correlation functional "
            "has no gradient-corrected form, but the run selected a GGA. Falling through would "
            "silently evaluate the functional at LDA level. This was an assert, which a release "
            "build compiles out.");
        (void)density;
        (void)gradient_density_squared;
        (void)exchange_correlation_potential;
        (void)gradient_correction_density;
        (void)exchange_correlation_energy_density;
    }

    /**
     * Compute XC potential and energy density (GGA interface, spin-polarized).
     * gradient_squared_up_up = |∇ρ↑|², gradient_up_dot_gradient_down = ∇ρ↑·∇ρ↓,
     * gradient_squared_down_down = |∇ρ↓|².
     */
    virtual void
    compute_gradient_corrected_spin(const std::vector<Real>& density_up,
                                    const std::vector<Real>& density_down,
                                    const std::vector<Real>& gradient_squared_up_up,
                                    const std::vector<Real>& gradient_up_dot_gradient_down,
                                    const std::vector<Real>& gradient_squared_down_down,
                                    std::vector<Real>& exchange_correlation_potential_up,
                                    std::vector<Real>& exchange_correlation_potential_down,
                                    std::vector<Real>& gradient_correction_up_up,
                                    std::vector<Real>& gradient_correction_up_down,
                                    std::vector<Real>& gradient_correction_down_down,
                                    std::vector<Real>& exchange_correlation_energy_density) const {
        /**
         * This default body is refused rather than reached: a spin-polarized GGA calculation
         * using a functional that did not override compute_gradient_corrected_spin() would silently
         * produce wrong physics.
         */
        throw std::logic_error(
            "compute_gradient_corrected_spin() not overridden: this exchange-correlation "
            "functional has no spin-polarized gradient-corrected form, but the run is both. "
            "This was an assert, which a release build compiles out.");
        (void)density_up;
        (void)density_down;
        (void)gradient_squared_up_up;
        (void)gradient_up_dot_gradient_down;
        (void)gradient_squared_down_down;
        (void)exchange_correlation_potential_up;
        (void)exchange_correlation_potential_down;
        (void)gradient_correction_up_up;
        (void)gradient_correction_up_down;
        (void)gradient_correction_down_down;
        (void)exchange_correlation_energy_density;
    }

    /**
     * Compute XC kernel f_xc(r) = d²E_xc/dρ² for DFPT linear response.
     * Default: compute via numerical differentiation of V_xc.
     */
    virtual void
    compute_exchange_correlation_kernel(const std::vector<Real>& density,
                                        std::vector<Real>& exchange_correlation_kernel) const {
        int number_of_grid_points = static_cast<int>(density.size());
        exchange_correlation_kernel.resize(number_of_grid_points);
        constexpr Real delta = 1e-6;
        std::vector<Real> density_plus(number_of_grid_points), density_minus(number_of_grid_points);
        for (int grid_index = 0; grid_index < number_of_grid_points; grid_index++) {
            density_plus[grid_index] = std::max(density[grid_index] + delta, delta);
            density_minus[grid_index] = std::max(density[grid_index] - delta, delta);
        }
        std::vector<Real> potential_plus(number_of_grid_points),
            potential_minus(number_of_grid_points), energy_density_plus(number_of_grid_points),
            energy_density_minus(number_of_grid_points);
        compute(density_plus, potential_plus, energy_density_plus);
        compute(density_minus, potential_minus, energy_density_minus);
        for (int grid_index = 0; grid_index < number_of_grid_points; grid_index++) {
            exchange_correlation_kernel[grid_index] =
                (potential_plus[grid_index] - potential_minus[grid_index]) /
                (density_plus[grid_index] - density_minus[grid_index]);
        }
    }

    /**
     * Compute spin-resolved XC kernel for LSDA.
     */
    virtual void
    compute_exchange_correlation_kernel_spin(const std::vector<Real>& density_up,
                                             const std::vector<Real>& density_down,
                                             std::vector<Real>& kernel_up_up,
                                             std::vector<Real>& kernel_up_down,
                                             std::vector<Real>& kernel_down_down) const {
        int number_of_grid_points = static_cast<int>(density_up.size());
        kernel_up_up.resize(number_of_grid_points);
        kernel_up_down.resize(number_of_grid_points);
        kernel_down_down.resize(number_of_grid_points);
        constexpr Real delta = 1e-6;

        std::vector<Real> density_up_plus(number_of_grid_points),
            density_up_minus(number_of_grid_points);
        for (int grid_index = 0; grid_index < number_of_grid_points; grid_index++) {
            density_up_plus[grid_index] = std::max(density_up[grid_index] + delta, delta);
            density_up_minus[grid_index] = std::max(density_up[grid_index] - delta, delta);
        }
        std::vector<Real> potential_up_plus(number_of_grid_points),
            potential_up_minus(number_of_grid_points), potential_down_plus(number_of_grid_points),
            potential_down_minus(number_of_grid_points),
            exchange_correlation_energy_density(number_of_grid_points);
        compute_spin(density_up_plus,
                     density_down,
                     potential_up_plus,
                     potential_down_plus,
                     exchange_correlation_energy_density);
        compute_spin(density_up_minus,
                     density_down,
                     potential_up_minus,
                     potential_down_minus,
                     exchange_correlation_energy_density);
        for (int grid_index = 0; grid_index < number_of_grid_points; grid_index++) {
            kernel_up_up[grid_index] =
                (potential_up_plus[grid_index] - potential_up_minus[grid_index]) /
                (density_up_plus[grid_index] - density_up_minus[grid_index]);
            kernel_up_down[grid_index] =
                (potential_down_plus[grid_index] - potential_down_minus[grid_index]) /
                (density_up_plus[grid_index] - density_up_minus[grid_index]);
        }

        std::vector<Real> density_down_plus(number_of_grid_points),
            density_down_minus(number_of_grid_points);
        for (int grid_index = 0; grid_index < number_of_grid_points; grid_index++) {
            density_down_plus[grid_index] = std::max(density_down[grid_index] + delta, delta);
            density_down_minus[grid_index] = std::max(density_down[grid_index] - delta, delta);
        }
        compute_spin(density_up,
                     density_down_plus,
                     potential_up_plus,
                     potential_down_plus,
                     exchange_correlation_energy_density);
        compute_spin(density_up,
                     density_down_minus,
                     potential_up_minus,
                     potential_down_minus,
                     exchange_correlation_energy_density);
        for (int grid_index = 0; grid_index < number_of_grid_points; grid_index++) {
            kernel_down_down[grid_index] =
                (potential_down_plus[grid_index] - potential_down_minus[grid_index]) /
                (density_down_plus[grid_index] - density_down_minus[grid_index]);
        }
    }
};

} // namespace q3
