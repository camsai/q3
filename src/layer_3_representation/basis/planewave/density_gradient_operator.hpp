#pragma once

/**
 * PlanewaveDensityGradientOperator — ∇ and ∇· of real-space fields, taken in
 * reciprocal space.
 *
 * The two transforms every gradient-dependent functional needs on a plane-wave
 * grid: the Cartesian gradient of a density given by its reciprocal-space
 * coefficients (multiply by iG, three inverse FFTs), and the divergence of a
 * real-space vector field subtracted from a potential (three forward FFTs,
 * contract with iG, one inverse FFT) -- the White-Bird evaluation of the
 * gradient term of V_xc.
 *
 * They were private to GradientCorrectedExchangeCorrelationPotentialCalculator.
 * They live here so that PlanewaveExchangeCorrelationEvaluation can offer the
 * same gradient and the same divergence to a functional that pulls ∇ρ and pushes
 * ∂e/∂(∇ρ) itself, with one implementation and therefore one set of numbers.
 */

#include <complex>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

/// Gradient and divergence on a plane-wave density grid.
class PlanewaveDensityGradientOperator {
  public:
    PlanewaveDensityGradientOperator(const PlanewaveBasis& planewave_basis,
                                     const Crystal& crystal_structure)
        : planewave_basis_(planewave_basis), crystal_structure_(crystal_structure) {}

    /// Real-space Cartesian gradient of a density given in reciprocal space.
    void compute_density_gradient(const std::vector<Complex>& density_g,
                                  std::vector<Real>& gradient_x,
                                  std::vector<Real>& gradient_y,
                                  std::vector<Real>& gradient_z) const {
        // density_g is compact (this rank's G-vectors, in the basis' local layout).
        const LocalDensityGLayout& layout = planewave_basis_.local_density_g_layout();
        Real two_pi_over_lattice_parameter = crystal_structure_.two_pi_over_lattice_parameter();
        std::vector<Complex> gradient_gx(static_cast<std::size_t>(layout.size()));
        std::vector<Complex> gradient_gy(static_cast<std::size_t>(layout.size()));
        std::vector<Complex> gradient_gz(static_cast<std::size_t>(layout.size()));
        for (int entry = 0; entry < layout.size(); ++entry) {
            Complex imaginary_rho_g = Complex(0.0, 1.0) * density_g[entry];
            Vector3D g_cartesian =
                planewave_basis_.g_vectors()[layout.global_g_indices()[entry]].g_cart *
                two_pi_over_lattice_parameter;
            gradient_gx[entry] = imaginary_rho_g * g_cartesian.x;
            gradient_gy[entry] = imaginary_rho_g * g_cartesian.y;
            gradient_gz[entry] = imaginary_rho_g * g_cartesian.z;
        }
        planewave_basis_.rho_compact_g_to_r(gradient_gx, gradient_x);
        planewave_basis_.rho_compact_g_to_r(gradient_gy, gradient_y);
        planewave_basis_.rho_compact_g_to_r(gradient_gz, gradient_z);
    }

    /// Subtract the divergence of the gradient-correction vector field from the potential.
    void subtract_gradient_divergence(const std::vector<Real>& field_x,
                                      const std::vector<Real>& field_y,
                                      const std::vector<Real>& field_z,
                                      std::vector<Real>& potential) const {
        // Forward, multiply by iG, back: every step is local to this rank's G-vectors.
        const LocalDensityGLayout& layout = planewave_basis_.local_density_g_layout();
        int local_grid_points = planewave_basis_.fft_rho().local_grid_points();
        Real two_pi_over_lattice_parameter = crystal_structure_.two_pi_over_lattice_parameter();

        std::vector<Complex> field_gx;
        std::vector<Complex> field_gy;
        std::vector<Complex> field_gz;
        planewave_basis_.rho_r_to_compact_g(field_x, field_gx);
        planewave_basis_.rho_r_to_compact_g(field_y, field_gy);
        planewave_basis_.rho_r_to_compact_g(field_z, field_gz);

        std::vector<Complex> divergence_g(static_cast<std::size_t>(layout.size()));
        for (int entry = 0; entry < layout.size(); ++entry) {
            Vector3D g_cartesian =
                planewave_basis_.g_vectors()[layout.global_g_indices()[entry]].g_cart *
                two_pi_over_lattice_parameter;
            divergence_g[entry] = Complex(0.0, 1.0) * (g_cartesian.x * field_gx[entry] +
                                                       g_cartesian.y * field_gy[entry] +
                                                       g_cartesian.z * field_gz[entry]);
        }
        std::vector<Real> divergence_real;
        planewave_basis_.rho_compact_g_to_r(divergence_g, divergence_real);
        for (int grid_index = 0; grid_index < local_grid_points; ++grid_index) {
            potential[grid_index] -= divergence_real[grid_index];
        }
    }

  private:
    const PlanewaveBasis& planewave_basis_;
    const Crystal& crystal_structure_;
};

} // namespace q3
