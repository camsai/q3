#pragma once

/**
 * SerialAssignedPlanewaveKineticPotentialTerm — −½∇·(v_τ∇ψ), applied through the
 * density grid.
 *
 * In reciprocal space ∇ψ has coefficients i(k+G)c, so
 *
 *     (H_τ c)_G = ½ Σ_α (k+G)_α · FT[ v_τ(r) · FT⁻¹[ (k+G)_α c ] ]_G .
 *
 * Each Cartesian component costs one inverse and one forward transform: three
 * round trips per vector, against the single one of the local potential. They
 * are taken on the density grid, where v_τ lives and where its product with ∇ψ
 * is represented without aliasing into the wavefunction sphere, so no filtering
 * of v_τ is needed. That is the simple, exact choice, and the slow one: a
 * filtered v_τ on the wavefunction grid would be several times cheaper.
 *
 * v_τ is in Rydberg per unit of τ in Hartree atomic units, the pair
 * ExchangeCorrelationEvaluationKineticEnergyDensity defines; with it the formula above is
 * the term's contribution to Q3's Rydberg Hamiltonian.
 *
 * Where each plane wave sits on the density grid, and its k+G, come from the
 * PlanewaveDensityGridTable the basis needs (create_planewave_density_grid_table()):
 * for the half sphere of a Γ-point basis the table also places the other half,
 * −conj of (k+G)_α c at −G, and the result is read back on the stored half.
 *
 * It needs the density grid whole on this process and refuses a distributed
 * one.
 */

#include <algorithm>
#include <complex>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/factory.hpp"
#include "layer_3_representation/basis/planewave/density_grid_table/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/init.hpp"

namespace q3 {

/// The kinetic-potential term for one spin channel's v_τ on the density grid.
class SerialAssignedPlanewaveKineticPotentialTerm : public PlanewaveKineticPotentialTerm {
  public:
    /// The term for `kinetic_potential`, v_τ on the density grid.
    SerialAssignedPlanewaveKineticPotentialTerm(const Crystal& crystal_structure,
                                                const PlanewaveBasis& planewave_basis,
                                                const KPointsGrid& kpoint_grid,
                                                std::vector<Real> kinetic_potential)
        : planewave_basis_(planewave_basis)
        , kinetic_potential_(std::move(kinetic_potential))
        , density_grid_table_(create_planewave_density_grid_table(
              crystal_structure, planewave_basis, kpoint_grid)) {
        const FFTGrid& grid = planewave_basis_.fft_rho();
        if (grid.local_grid_points() != grid.total_grid_points()) {
            throw std::runtime_error(
                "A functional that depends on the kinetic energy density cannot run with the "
                "density grid distributed over MPI ranks; use one rank per k-point pool.");
        }
        if (static_cast<int>(kinetic_potential_.size()) != grid.total_grid_points()) {
            throw std::invalid_argument(
                "The kinetic potential must cover the density grid: expected " +
                std::to_string(grid.total_grid_points()) + " values, got " +
                std::to_string(kinetic_potential_.size()));
        }
    }

    /// Tabulate k+G and where each plane wave sits on the density grid.
    void prepare_kpoint(int kpoint_index,
                        int number_of_plane_waves,
                        const std::vector<int>& g_vector_indices) override {
        density_grid_table_->prepare_kpoint(kpoint_index, number_of_plane_waves, g_vector_indices);
    }

    /// Add ½ Σ_α (k+G)_α FT[v_τ FT⁻¹[(k+G)_α c]] to each vector's H|ψ⟩.
    void add_to(const Complex* input_wavefunctions,
                Complex* output_hamiltonian_wavefunctions,
                int number_of_vectors) const override {
        const FFTGrid& grid = planewave_basis_.fft_rho();
        const int grid_points = grid.total_grid_points();
        const int number_of_plane_waves = density_grid_table_->number_of_plane_waves();
        // The transforms are unnormalised in both directions: a round trip multiplies by N.
        const Real half_over_grid_points = 0.5 / static_cast<Real>(grid_points);
        std::vector<Complex> workspace(
            static_cast<std::size_t>(std::max(grid_points, grid.local_g_space_points())));

        for (int vector_index = 0; vector_index < number_of_vectors; ++vector_index) {
            const std::size_t offset =
                static_cast<std::size_t>(vector_index) * number_of_plane_waves;
            const Complex* coefficients = input_wavefunctions + offset;
            Complex* result = output_hamiltonian_wavefunctions + offset;
            for (int direction = 0; direction < 3; ++direction) {
                std::fill(workspace.begin(), workspace.end(), Complex(0.0, 0.0));
                density_grid_table_->scatter_momentum_component(
                    direction, coefficients, workspace.data());
                grid.inverse_raw(workspace.data());
                for (int point = 0; point < grid_points; ++point) {
                    workspace[static_cast<std::size_t>(point)] *=
                        kinetic_potential_[static_cast<std::size_t>(point)];
                }
                grid.forward(workspace.data());
                density_grid_table_->add_momentum_component(
                    direction, workspace.data(), half_over_grid_points, result);
            }
        }
    }

  private:
    const PlanewaveBasis& planewave_basis_;
    std::vector<Real> kinetic_potential_;
    std::unique_ptr<PlanewaveDensityGridTable> density_grid_table_;
};

} // namespace q3
