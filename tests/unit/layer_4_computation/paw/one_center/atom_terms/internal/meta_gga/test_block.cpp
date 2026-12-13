/**
 * One block of radial points: a functional whose energy density is linear in
 * ρ and τ, e = Σ_σ (ρ_σ + 2 τ_σ), evaluated on a uniform density and a uniform
 * τ, comes back as the energy and potentials that can be written down.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/block.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_evaluation.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_fields.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/species_context_fixture.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "utils/paw_dataset.hpp"

using namespace q3;
using namespace q3::paw_one_center;

namespace {

/// e = Σ_σ (ρ_σ + 2 τ_σ): ∂e/∂ρ_σ = 1, ∂e/∂τ_σ = 2, and no dependence on the gradient.
class LinearInDensityAndKineticEnergyDensity : public PointwiseMetaGGAExchangeCorrelation {
  public:
    /// For `number_of_spin_components` spin channels.
    explicit LinearInDensityAndKineticEnergyDensity(int number_of_spin_components)
        : number_of_spin_components_(number_of_spin_components) {}

    /// The spin mode given at construction.
    [[nodiscard]] int number_of_spin_components() const override {
        return number_of_spin_components_;
    }

    /// e and its constant derivatives at every point.
    void compute(const std::vector<Real>& density,
                 const std::vector<Real>& gradient_products,
                 const std::vector<Real>& kinetic_energy_density,
                 std::vector<Real>& energy_density,
                 std::vector<Real>& density_derivative,
                 std::vector<Real>& gradient_product_derivative,
                 std::vector<Real>& kinetic_energy_density_derivative) const override {
        const std::size_t channels = static_cast<std::size_t>(number_of_spin_components_);
        const std::size_t points = density.size() / channels;
        energy_density.assign(points, 0.0);
        for (std::size_t point = 0; point < points; point++) {
            for (std::size_t spin = 0; spin < channels; spin++) {
                energy_density[point] += density[point * channels + spin] +
                                         2.0 * kinetic_energy_density[point * channels + spin];
            }
        }
        density_derivative.assign(density.size(), 1.0);
        gradient_product_derivative.assign(gradient_products.size(), 0.0);
        kinetic_energy_density_derivative.assign(kinetic_energy_density.size(), 2.0);
    }

  private:
    int number_of_spin_components_;
};

} // namespace

TEST(MetaGGAOneCenterBlock, ProjectsALinearFunctionalOntoTheRadialGrid) {
    const auto carbon = test_support::load_paw_dataset("C");
    const SpeciesOneCenterContext context = test_support::carbon_species_context(*carbon);
    const int mesh_size = carbon->mesh_size;
    const int number_of_lm = density_lm_count(*carbon);
    const int number_of_spin_channels = 2;
    const Real inverse_y00 = std::sqrt(constants::four_pi);

    // ρ_σ = 0.2 and valence τ_σ = 0.05 everywhere: only L = 0, r-weighted by r².
    LmChannels density(static_cast<std::size_t>(number_of_lm),
                       std::vector<Real>(static_cast<std::size_t>(mesh_size), 0.0));
    LmChannels kinetic_energy_density = density;
    for (int point = 0; point < mesh_size; point++) {
        const Real radius = carbon->radial_grid[point];
        density[0][point] = 0.2 * inverse_y00 * radius * radius;
        kinetic_energy_density[0][point] = 0.05 * inverse_y00 * radius * radius;
    }
    const std::vector<Real> no_core(static_cast<std::size_t>(mesh_size), 0.0);
    // τ_c = 0.6, so each of the two channels carries 0.3.
    const std::vector<Real> core_kinetic_energy_density(static_cast<std::size_t>(mesh_size), 0.6);
    const MetaGGAOneCenterBranchFields fields(*carbon,
                                              {&density, &density},
                                              no_core,
                                              {&kinetic_energy_density, &kinetic_energy_density},
                                              core_kinetic_energy_density);

    const LinearInDensityAndKineticEnergyDensity functional(number_of_spin_channels);
    MetaGGAOneCenterBlock block(context, number_of_spin_channels, number_of_lm);
    MetaGGAOneCenterBranchEvaluation branch(number_of_spin_channels, number_of_lm, mesh_size);
    std::vector<Real> radial_energy(static_cast<std::size_t>(mesh_size), 0.0);
    const int block_start = 200;
    const int block_points = 7;
    ASSERT_LE(block_points, MetaGGAOneCenterBlock::radial_block_size);
    block.assemble(context, fields, block_start, block_points);
    block.evaluate(functional);
    block.project(context, block_start, block_points, radial_energy, branch);

    // e = 2 · (0.2 + 2 · (0.05 + 0.3)) at every direction, times 4π r².
    const Real energy_density = 2.0 * (0.2 + 2.0 * (0.05 + 0.3));
    for (int point = block_start; point < block_start + block_points; point++) {
        const Real radius = carbon->radial_grid[point];
        EXPECT_NEAR(radial_energy[point],
                    constants::four_pi * energy_density * radius * radius,
                    1e-10 * radius * radius);
        for (int spin = 0; spin < number_of_spin_channels; spin++) {
            // A constant projected on Y_00 is the constant times √(4π), and nothing on any other.
            EXPECT_NEAR(
                branch.exchange_correlation_potential_lm[spin][0][point], inverse_y00, 1e-11);
            EXPECT_NEAR(branch.kinetic_energy_density_potential_lm[spin][0][point],
                        2.0 * inverse_y00,
                        1e-11);
            for (int lm = 1; lm < number_of_lm; lm++) {
                EXPECT_NEAR(branch.exchange_correlation_potential_lm[spin][lm][point], 0.0, 1e-11);
                EXPECT_NEAR(
                    branch.kinetic_energy_density_potential_lm[spin][lm][point], 0.0, 1e-11);
            }
            // The functional does not depend on the gradient, so the by-parts weights vanish.
            for (int lm = 0; lm < number_of_lm; lm++) {
                EXPECT_DOUBLE_EQ(branch.gradient_radial_weight_lm[spin][lm][point], 0.0);
                EXPECT_DOUBLE_EQ(branch.gradient_angular_weight_lm[spin][lm][point], 0.0);
            }
        }
    }
    // Points outside the block are left as they were.
    EXPECT_DOUBLE_EQ(radial_energy[block_start - 1], 0.0);
    EXPECT_DOUBLE_EQ(radial_energy[block_start + block_points], 0.0);
    EXPECT_DOUBLE_EQ(branch.exchange_correlation_potential_lm[0][0][block_start - 1], 0.0);
}
