/**
 * The one-center terms of a functional that reads the kinetic energy density.
 *
 * Three functionals are put through MetaGGAOneCenterAtomTerms, each isolating
 * one thing:
 *
 *   - A functional of the density and its gradient alone (PBE, wrapped so that
 *     it is handed τ and ignores it) must give what PointwiseOneCenterAtomTerms
 *     gives for PBE, in one spin channel and in two with a moment: the density
 *     and gradient plumbing of the new routine against the engine that is
 *     validated against Quantum ESPRESSO.
 *   - A functional that is τ itself, e = Σ_σ τ_σ, has ∂e/∂τ = 1 and nothing
 *     else, and the Hartree energy beside it is quadratic, so a central
 *     difference of the energy is exact: D_ij against ∂E/∂ρ_ij to rounding,
 *     which checks the new τ term of D with no functional in the way.
 *   - r2SCAN, the real case: D_ij against a central difference of the energy,
 *     unpolarized and spin-polarized, and the angular quadrature converged.
 *
 * The tolerances were established on these datasets.
 */

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/math/integration/simpson.hpp"
#include "layer_0_core/math/spherical/coefficients.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_3_representation/pseudopotential/paw/internal/core_kinetic_energy_density.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/libxc.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/libxc.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/result.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/meta_gga.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/pointwise.hpp"
#include "layer_4_computation/paw/one_center/convention/factory.hpp"
#include "layer_4_computation/paw/one_center/convention/init.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"
#include "layer_4_computation/paw/one_center/gradient.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"
#include "utils/paw_dataset.hpp"
#include <gtest/gtest.h>
#include <xc.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q3;
using namespace q3::paw_one_center;

namespace {

/// One dataset with its context prepared by the atom terms under test.
struct Fixture {
    std::unique_ptr<PawPseudopotential> paw;
    SpeciesOneCenterContext context;

    Fixture(const std::string& element, OneCenterAtomTerms& atom_terms, int angular_order = 0)
        : paw(test_support::load_paw_dataset(element)) {
        context.pseudopotential = paw.get();
        context.expansion = expand_channels(*paw);
        context.gaunt = generate_gaunt_coefficients(maximum_partial_wave_angular_momentum(*paw));
        context.convention = create_one_center_convention(*paw);
        atom_terms.prepare_species(context, angular_order);
    }
};

/**
 * Occupancies of physical size in `number_of_spins` channels: the dataset's
 * reference occupations on the diagonal, shared between the channels with a
 * moment when there are two, plus small symmetric off-diagonal mixing so the
 * cross terms an SCF produces are exercised.
 */
OnSiteOccupancies physical_occupancies(const Fixture& fixture, int number_of_spins) {
    const ChannelExpansion& expansion = fixture.context.expansion;
    auto occupancies = OnSiteOccupancies::zeros(expansion.size(), number_of_spins);
    for (int spin = 0; spin < number_of_spins; spin++) {
        const Real share =
            number_of_spins == 1 ? 1.0 : (spin == 0 ? 0.6 : 0.4); // a moment, for two channels
        for (int index = 0; index < expansion.size(); index++) {
            int radial = expansion.radial_channel[index];
            int degeneracy = 2 * expansion.angular_momentum[index] + 1;
            Real reference = radial < static_cast<int>(fixture.paw->channel_occupations.size())
                                 ? fixture.paw->channel_occupations[radial]
                                 : 0.0;
            occupancies.at(spin, index, index) = share * (reference / degeneracy + 0.05);
        }
        for (int first = 0; first < expansion.size(); first++) {
            for (int second = first + 1; second < expansion.size(); second++) {
                Real value = share * 0.01 * ((first + second + spin) % 3 - 1);
                occupancies.at(spin, first, second) = value;
                occupancies.at(spin, second, first) = value;
            }
        }
    }
    return occupancies;
}

/// Σ_spin (E¹ − Ẽ¹): the one-center energy of an atom result.
Real total_energy(const OneCenterAtomResult& result) {
    Real total = 0.0;
    for (const OneCenterEnergy& energy : result.energies)
        total += energy.total();
    return total;
}

/// The largest absolute element of `matrix`.
Real largest_element(const std::vector<Real>& matrix) {
    Real largest = 0.0;
    for (Real value : matrix)
        largest = std::max(largest, std::abs(value));
    return largest;
}

/**
 * The largest difference, relative to the largest element of D of channel
 * `spin`, between D_ij and a central difference of the energy over a spread of
 * symmetrized pairs of that channel: every `first_stride`-th row and, from the
 * diagonal on, every `second_stride`-th column. A representative spread, not
 * all pairs: each pair costs two evaluations of the atom.
 */
Real worst_departure_from_energy_derivative(const OneCenterAtomTerms& atom_terms,
                                            const Fixture& fixture,
                                            const OnSiteOccupancies& base,
                                            int spin,
                                            Real step,
                                            int first_stride = 3,
                                            int second_stride = 4) {
    const OneCenterAtomResult at_base = atom_terms.compute(fixture.context, base);
    const std::vector<Real>& d_matrix = at_base.d_matrices[static_cast<std::size_t>(spin)];
    const int number_of_channels = fixture.context.expansion.size();
    const Real scale = largest_element(d_matrix);
    EXPECT_GT(scale, 1e-6);

    Real worst = 0.0;
    for (int first = 0; first < number_of_channels; first += first_stride) {
        for (int second = first; second < number_of_channels; second += second_stride) {
            auto plus = base;
            auto minus = base;
            if (first == second) {
                plus.at(spin, first, first) += step;
                minus.at(spin, first, first) -= step;
            } else {
                plus.at(spin, first, second) += 0.5 * step;
                plus.at(spin, second, first) += 0.5 * step;
                minus.at(spin, first, second) -= 0.5 * step;
                minus.at(spin, second, first) -= 0.5 * step;
            }
            const Real derivative = (total_energy(atom_terms.compute(fixture.context, plus)) -
                                     total_energy(atom_terms.compute(fixture.context, minus))) /
                                    (2.0 * step);
            const Real predicted =
                d_matrix[static_cast<std::size_t>(first) * number_of_channels + second];
            worst = std::max(worst, std::abs(derivative - predicted) / scale);
        }
    }
    return worst;
}

/// PBE handed τ and ignoring it: a meta-GGA form of a functional of the density alone.
class GradientCorrectedAsMetaGGA : public PointwiseMetaGGAExchangeCorrelation {
  public:
    explicit GradientCorrectedAsMetaGGA(const PointwiseExchangeCorrelation& functional)
        : functional_(functional) {}

    /// The spin mode this stand-in evaluates in.
    [[nodiscard]] int number_of_spin_components() const override {
        return 1;
    }

    /// The stand-in's energy density and derivatives, in the layout the interface states.
    void compute(const std::vector<Real>& density,
                 const std::vector<Real>& gradient_products,
                 const std::vector<Real>& /*kinetic_energy_density*/,
                 std::vector<Real>& energy_density,
                 std::vector<Real>& density_derivative,
                 std::vector<Real>& gradient_product_derivative,
                 std::vector<Real>& kinetic_energy_density_derivative) const override {
        std::vector<Real> energy_per_particle(density.size());
        density_derivative.assign(density.size(), 0.0);
        gradient_product_derivative.assign(density.size(), 0.0);
        functional_.compute_gradient_corrected(density,
                                               gradient_products,
                                               density_derivative,
                                               gradient_product_derivative,
                                               energy_per_particle);
        energy_density.resize(density.size());
        for (std::size_t point = 0; point < density.size(); point++)
            energy_density[point] = energy_per_particle[point] * density[point];
        kinetic_energy_density_derivative.assign(density.size(), 0.0);
    }

  private:
    const PointwiseExchangeCorrelation& functional_;
};

/**
 * Spin-polarized PBE handed τ and ignoring it, in the meta-GGA layout of two
 * channels: densities (↑, ↓) and gradient products (↑↑, ↑↓, ↓↓) per point.
 */
class SpinPolarizedGradientCorrectedAsMetaGGA : public PointwiseMetaGGAExchangeCorrelation {
  public:
    explicit SpinPolarizedGradientCorrectedAsMetaGGA(const PointwiseExchangeCorrelation& functional)
        : functional_(functional) {}

    /// The spin mode this stand-in evaluates in.
    [[nodiscard]] int number_of_spin_components() const override {
        return 2;
    }

    /// The stand-in's energy density and derivatives, in the layout the interface states.
    void compute(const std::vector<Real>& density,
                 const std::vector<Real>& gradient_products,
                 const std::vector<Real>& /*kinetic_energy_density*/,
                 std::vector<Real>& energy_density,
                 std::vector<Real>& density_derivative,
                 std::vector<Real>& gradient_product_derivative,
                 std::vector<Real>& kinetic_energy_density_derivative) const override {
        const std::size_t points = density.size() / 2;
        std::vector<Real> up(points), down(points);
        std::vector<Real> up_up(points), up_down(points), down_down(points);
        for (std::size_t point = 0; point < points; point++) {
            up[point] = density[2 * point];
            down[point] = density[2 * point + 1];
            up_up[point] = gradient_products[3 * point];
            up_down[point] = gradient_products[3 * point + 1];
            down_down[point] = gradient_products[3 * point + 2];
        }
        std::vector<Real> potential_up(points), potential_down(points);
        std::vector<Real> derivative_up_up(points), derivative_up_down(points),
            derivative_down_down(points);
        std::vector<Real> energy_per_particle(points);
        functional_.compute_gradient_corrected_spin(up,
                                                    down,
                                                    up_up,
                                                    up_down,
                                                    down_down,
                                                    potential_up,
                                                    potential_down,
                                                    derivative_up_up,
                                                    derivative_up_down,
                                                    derivative_down_down,
                                                    energy_per_particle);
        energy_density.resize(points);
        density_derivative.resize(2 * points);
        gradient_product_derivative.resize(3 * points);
        for (std::size_t point = 0; point < points; point++) {
            energy_density[point] = energy_per_particle[point] * (up[point] + down[point]);
            density_derivative[2 * point] = potential_up[point];
            density_derivative[2 * point + 1] = potential_down[point];
            gradient_product_derivative[3 * point] = derivative_up_up[point];
            gradient_product_derivative[3 * point + 1] = derivative_up_down[point];
            gradient_product_derivative[3 * point + 2] = derivative_down_down[point];
        }
        kinetic_energy_density_derivative.assign(2 * points, 0.0);
    }

  private:
    const PointwiseExchangeCorrelation& functional_;
};

/// e = Σ_σ τ_σ: the functional that is the kinetic energy density.
class KineticEnergyDensityItself : public PointwiseMetaGGAExchangeCorrelation {
  public:
    explicit KineticEnergyDensityItself(int spin_components) : spin_components_(spin_components) {}

    /// The spin mode this stand-in evaluates in.
    [[nodiscard]] int number_of_spin_components() const override {
        return spin_components_;
    }

    /// The stand-in's energy density and derivatives, in the layout the interface states.
    void compute(const std::vector<Real>& density,
                 const std::vector<Real>& gradient_products,
                 const std::vector<Real>& kinetic_energy_density,
                 std::vector<Real>& energy_density,
                 std::vector<Real>& density_derivative,
                 std::vector<Real>& gradient_product_derivative,
                 std::vector<Real>& kinetic_energy_density_derivative) const override {
        const std::size_t channels = static_cast<std::size_t>(spin_components_);
        const std::size_t points = density.size() / channels;
        energy_density.assign(points, 0.0);
        for (std::size_t point = 0; point < points; point++)
            for (std::size_t spin = 0; spin < channels; spin++)
                energy_density[point] += kinetic_energy_density[point * channels + spin];
        density_derivative.assign(density.size(), 0.0);
        gradient_product_derivative.assign(gradient_products.size(), 0.0);
        kinetic_energy_density_derivative.assign(kinetic_energy_density.size(), 1.0);
    }

  private:
    int spin_components_;
};

/// The absolute convention with its option to take the core's exchange-correlation out on.
class CoreExchangeCorrelationRemovingConvention : public PawOneCenterConvention {
  public:
    /// The absolute convention's options, with the core's exchange-correlation taken out.
    [[nodiscard]] OneCenterOptions options() const override {
        OneCenterOptions options;
        options.subtract_core_exchange_correlation = true;
        return options;
    }
};

/**
 * Σ_shells 2(2l+1) ⟨u| −½ d²/dr² + l(l+1)/(2r²) |u⟩: the kinetic energy of the
 * dataset's closed core shells, in hartree, from the second derivative of
 * their orbitals rather than from the slopes the code under test builds τ_c
 * from.
 */
Real core_kinetic_energy_from_orbitals(const PawPseudopotential& paw) {
    Real total = 0.0;
    for (const CoreOrbital& orbital : paw.core_orbitals) {
        const Real centrifugal =
            static_cast<Real>(orbital.angular_momentum * (orbital.angular_momentum + 1));
        const std::vector<Real> slope = derivative_in_index_space(
            orbital.radial_values, paw.radial_grid_derivative, paw.mesh_size);
        const std::vector<Real> curvature =
            derivative_in_index_space(slope, paw.radial_grid_derivative, paw.mesh_size);
        std::vector<Real> integrand(static_cast<std::size_t>(paw.mesh_size));
        for (int point = 0; point < paw.mesh_size; point++) {
            const Real radius = paw.radial_grid[point];
            integrand[point] = 0.5 * orbital.radial_values[point] *
                               (-curvature[point] +
                                centrifugal * orbital.radial_values[point] / (radius * radius));
        }
        total += 2.0 * static_cast<Real>(2 * orbital.angular_momentum + 1) *
                 simpson_rule(integrand, paw.radial_grid_derivative, paw.mesh_size);
    }
    return total;
}

/// 4π ∫ r² τ(r) dr of a spherical field on the radial mesh of `paw`.
Real spherical_integral(const std::vector<Real>& values, const PawPseudopotential& paw) {
    std::vector<Real> integrand(static_cast<std::size_t>(paw.mesh_size));
    for (int point = 0; point < paw.mesh_size; point++) {
        const Real radius = paw.radial_grid[point];
        integrand[point] = constants::four_pi * radius * radius * values[point];
    }
    return simpson_rule(integrand, paw.radial_grid_derivative, paw.mesh_size);
}

constexpr int pbe_exchange_id = XC_GGA_X_PBE;
constexpr int pbe_correlation_id = XC_GGA_C_PBE;

} // namespace

TEST(MetaGGAOneCenterAtomTermsTest, FunctionalOfTheDensityAloneGivesThePointwiseTerms) {
    for (const auto& element : {"Si", "Cu"}) {
        XC_LibXC pbe(pbe_exchange_id, pbe_correlation_id);
        PointwiseOneCenterAtomTerms pointwise(pbe);
        GradientCorrectedAsMetaGGA pbe_with_kinetic_energy_density(pbe);
        MetaGGAOneCenterAtomTerms meta_gga(pbe_with_kinetic_energy_density);

        Fixture pointwise_fixture(element, pointwise);
        Fixture meta_gga_fixture(element, meta_gga);
        const OnSiteOccupancies occupancies = physical_occupancies(pointwise_fixture, 1);

        const OneCenterAtomResult expected =
            pointwise.compute(pointwise_fixture.context, occupancies);
        const OneCenterAtomResult actual = meta_gga.compute(meta_gga_fixture.context, occupancies);

        /**
         * The same integrals in a different order of summation: one call to
         * the functional for a block of radial points instead of one per
         * point. Measured below 1e-12 of each energy.
         */
        const OneCenterEnergy& expected_energy = expected.energies[0];
        const OneCenterEnergy& actual_energy = actual.energies[0];
        EXPECT_NEAR(actual_energy.all_electron.hartree_energy,
                    expected_energy.all_electron.hartree_energy,
                    1e-11 * std::abs(expected_energy.all_electron.hartree_energy))
            << element;
        EXPECT_NEAR(actual_energy.pseudo.hartree_energy,
                    expected_energy.pseudo.hartree_energy,
                    1e-11 * std::abs(expected_energy.pseudo.hartree_energy))
            << element;
        EXPECT_NEAR(actual_energy.all_electron.xc_energy,
                    expected_energy.all_electron.xc_energy,
                    1e-10 * std::abs(expected_energy.all_electron.xc_energy))
            << element;
        EXPECT_NEAR(actual_energy.pseudo.xc_energy,
                    expected_energy.pseudo.xc_energy,
                    1e-10 * std::abs(expected_energy.pseudo.xc_energy))
            << element;

        const Real scale = largest_element(expected.d_matrices[0]);
        ASSERT_EQ(actual.d_matrices[0].size(), expected.d_matrices[0].size());
        for (std::size_t index = 0; index < expected.d_matrices[0].size(); index++) {
            EXPECT_NEAR(actual.d_matrices[0][index], expected.d_matrices[0][index], 1e-9 * scale)
                << element << " element " << index;
        }
    }
}

TEST(MetaGGAOneCenterAtomTermsTest,
     SpinPolarizedFunctionalOfTheDensityAloneGivesThePointwiseTerms) {
    /**
     * With a moment, so the cross product ∇ρ↑·∇ρ↓ and its derivative differ
     * from the same-spin ones: a pair handed to the wrong channel or in the
     * wrong order would show here, where it would cancel at equal channels.
     */
    for (const auto& element : {"Si", "Cu"}) {
        XC_LibXC pbe(pbe_exchange_id, pbe_correlation_id, 2);
        PointwiseOneCenterAtomTerms pointwise(pbe);
        SpinPolarizedGradientCorrectedAsMetaGGA pbe_with_kinetic_energy_density(pbe);
        MetaGGAOneCenterAtomTerms meta_gga(pbe_with_kinetic_energy_density);

        Fixture pointwise_fixture(element, pointwise);
        Fixture meta_gga_fixture(element, meta_gga);
        const OnSiteOccupancies occupancies = physical_occupancies(pointwise_fixture, 2);

        const OneCenterAtomResult expected =
            pointwise.compute(pointwise_fixture.context, occupancies);
        const OneCenterAtomResult actual = meta_gga.compute(meta_gga_fixture.context, occupancies);

        ASSERT_EQ(actual.energies.size(), 2U);
        ASSERT_EQ(expected.energies.size(), 2U);
        const OneCenterEnergy& expected_energy = expected.energies[0];
        const OneCenterEnergy& actual_energy = actual.energies[0];
        EXPECT_NEAR(actual_energy.all_electron.hartree_energy,
                    expected_energy.all_electron.hartree_energy,
                    1e-11 * std::abs(expected_energy.all_electron.hartree_energy))
            << element;
        EXPECT_NEAR(actual_energy.all_electron.xc_energy,
                    expected_energy.all_electron.xc_energy,
                    1e-10 * std::abs(expected_energy.all_electron.xc_energy))
            << element;
        EXPECT_NEAR(actual_energy.pseudo.xc_energy,
                    expected_energy.pseudo.xc_energy,
                    1e-10 * std::abs(expected_energy.pseudo.xc_energy))
            << element;
        EXPECT_NEAR(
            total_energy(actual), total_energy(expected), 1e-10 * std::abs(total_energy(expected)))
            << element;

        for (int spin = 0; spin < 2; spin++) {
            const Real scale = largest_element(expected.d_matrices[spin]);
            ASSERT_EQ(actual.d_matrices[spin].size(), expected.d_matrices[spin].size());
            for (std::size_t index = 0; index < expected.d_matrices[spin].size(); index++) {
                EXPECT_NEAR(
                    actual.d_matrices[spin][index], expected.d_matrices[spin][index], 1e-9 * scale)
                    << element << " channel " << spin << " element " << index;
            }
        }
        // The two channels' D differ: the moment is seen.
        EXPECT_GT(std::abs(expected.d_matrices[0][0] - expected.d_matrices[1][0]), 1e-6) << element;
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, KineticTermOfDIsTheDerivativeOfTheEnergy) {
    /**
     * With e = Σ τ the exchange-correlation energy is linear in the
     * occupancies and Hartree is quadratic, so the central difference has no
     * truncation error at any step and the comparison is at rounding.
     */
    for (int number_of_spins : {1, 2}) {
        KineticEnergyDensityItself functional(number_of_spins);
        MetaGGAOneCenterAtomTerms atom_terms(functional);
        Fixture fixture("Si", atom_terms);
        const OnSiteOccupancies occupancies = physical_occupancies(fixture, number_of_spins);
        for (int spin = 0; spin < number_of_spins; spin++) {
            EXPECT_LT(worst_departure_from_energy_derivative(
                          atom_terms, fixture, occupancies, spin, 1e-2),
                      1e-9)
                << "Si, " << number_of_spins << " spin channel(s), channel " << spin;
        }
    }

    // Copper adds the d channels; a sparser spread of its 18 x 18 pairs keeps the test short.
    KineticEnergyDensityItself functional(1);
    MetaGGAOneCenterAtomTerms atom_terms(functional);
    Fixture fixture("Cu", atom_terms);
    const OnSiteOccupancies occupancies = physical_occupancies(fixture, 1);
    EXPECT_LT(
        worst_departure_from_energy_derivative(atom_terms, fixture, occupancies, 0, 1e-2, 7, 9),
        1e-9)
        << "Cu";
}

TEST(MetaGGAOneCenterAtomTermsTest, KineticEnergyOfTheCoreEntersTheEnergyAndNotD) {
    /**
     * With e = Σ τ the energy of an atom with no valence occupancy is the
     * core's alone, ∫τ_c − ∫τ̃_c, and D, which is the derivative with respect
     * to the valence occupancies, is the same with or without it.
     */
    KineticEnergyDensityItself functional(1);
    MetaGGAOneCenterAtomTerms atom_terms(functional);
    Fixture fixture("Si", atom_terms);
    const auto empty = OnSiteOccupancies::zeros(fixture.context.expansion.size());
    const OneCenterAtomResult core_only = atom_terms.compute(fixture.context, empty);
    EXPECT_NEAR(core_only.energies[0].all_electron.hartree_energy, 0.0, 1e-12);

    /**
     * The all-electron branch holds the kinetic energy of the core shells,
     * from their orbitals' second derivatives here (about 286 Ha for silicon,
     * where the pseudized core holds about 11 Ha), and the pseudo branch the
     * integral of the pseudized τ̃_c the dataset class built. The two forms of
     * the shells' kinetic energy are equal analytically; measured 3.6e-5 apart,
     * which is the second derivative of the 1s orbital on the logarithmic mesh,
     * where that shell is steepest.
     */
    const Real core_kinetic_energy = core_kinetic_energy_from_orbitals(*fixture.paw);
    const PawCoreKineticEnergyDensity core = fixture.paw->core_kinetic_energy_density();
    const Real pseudized_kinetic_energy = spherical_integral(core.pseudized(), *fixture.paw);
    EXPECT_GT(core_kinetic_energy, 100.0);
    EXPECT_NEAR(core_only.energies[0].all_electron.xc_energy,
                core_kinetic_energy,
                1e-4 * core_kinetic_energy);
    EXPECT_NEAR(core_only.energies[0].pseudo.xc_energy,
                pseudized_kinetic_energy,
                1e-9 * pseudized_kinetic_energy);

    const OnSiteOccupancies occupancies = physical_occupancies(fixture, 1);
    const OneCenterAtomResult with_valence = atom_terms.compute(fixture.context, occupancies);
    Fixture no_core("Si", atom_terms);
    no_core.paw->core_orbitals.clear();
    std::fill(no_core.paw->charge_core_all_electron.radial_values.begin(),
              no_core.paw->charge_core_all_electron.radial_values.end(),
              0.0);
    std::fill(no_core.paw->charge_core.radial_values.begin(),
              no_core.paw->charge_core.radial_values.end(),
              0.0);
    atom_terms.prepare_species(no_core.context, 0);
    const OneCenterAtomResult without_core = atom_terms.compute(no_core.context, occupancies);
    const Real scale = largest_element(with_valence.d_matrices[0]);
    for (std::size_t index = 0; index < with_valence.d_matrices[0].size(); index++) {
        EXPECT_NEAR(
            with_valence.d_matrices[0][index], without_core.d_matrices[0][index], 1e-11 * scale)
            << "element " << index;
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, DMatrixIsTheDerivativeOfTheEnergyForR2SCAN) {
    for (const auto& element : {"Si", "C"}) {
        LibXCMetaGGAExchangeCorrelationFunctional functional(
            XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
        MetaGGAOneCenterAtomTerms atom_terms(functional);
        Fixture fixture(element, atom_terms);
        const OnSiteOccupancies occupancies = physical_occupancies(fixture, 1);
        const Real worst =
            worst_departure_from_energy_derivative(atom_terms, fixture, occupancies, 0, 1e-3);
        std::ostringstream measured;
        measured << std::scientific << worst;
        RecordProperty(std::string("worst_relative_") + element, measured.str());
        /**
         * Measured: about 1e-6 of the largest element for both, the level the
         * same gate reaches for PBE on these datasets (energy_and_d_matrix
         * test), where it is set by the kink of the energy wherever a
         * perturbation moves the compensated pseudo density through zero.
         */
        EXPECT_LT(worst, 1e-5) << element;
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, DMatrixIsTheDerivativeOfTheEnergyForSpinPolarizedR2SCAN) {
    LibXCMetaGGAExchangeCorrelationFunctional functional(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 2, "r2scan");
    MetaGGAOneCenterAtomTerms atom_terms(functional);
    Fixture fixture("Si", atom_terms);
    const OnSiteOccupancies occupancies = physical_occupancies(fixture, 2);
    for (int spin = 0; spin < 2; spin++) {
        const Real worst =
            worst_departure_from_energy_derivative(atom_terms, fixture, occupancies, spin, 1e-3);
        std::ostringstream measured;
        measured << std::scientific << worst;
        RecordProperty("worst_relative_channel_" + std::to_string(spin), measured.str());
        EXPECT_LT(worst, 1e-5) << "channel " << spin;
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, EqualSpinChannelsGiveTheUnpolarizedEnergies) {
    LibXCMetaGGAExchangeCorrelationFunctional unpolarized(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    LibXCMetaGGAExchangeCorrelationFunctional polarized(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 2, "r2scan");
    MetaGGAOneCenterAtomTerms unpolarized_terms(unpolarized);
    MetaGGAOneCenterAtomTerms polarized_terms(polarized);
    Fixture unpolarized_fixture("Si", unpolarized_terms);
    Fixture polarized_fixture("Si", polarized_terms);

    const OnSiteOccupancies total = physical_occupancies(unpolarized_fixture, 1);
    auto halves = OnSiteOccupancies::zeros(total.number_of_channels, 2);
    for (int spin = 0; spin < 2; spin++)
        for (int first = 0; first < total.number_of_channels; first++)
            for (int second = 0; second < total.number_of_channels; second++)
                halves.at(spin, first, second) = 0.5 * total.at(0, first, second);

    const OneCenterAtomResult expected =
        unpolarized_terms.compute(unpolarized_fixture.context, total);
    const OneCenterAtomResult actual = polarized_terms.compute(polarized_fixture.context, halves);
    EXPECT_NEAR(
        total_energy(actual), total_energy(expected), 1e-9 * std::abs(total_energy(expected)));
    EXPECT_NEAR(actual.energies[0].all_electron.xc_energy,
                expected.energies[0].all_electron.xc_energy,
                1e-9 * std::abs(expected.energies[0].all_electron.xc_energy));
    // Each channel's D is the unpolarized one: ∂E/∂ρ_σ at equal channels.
    const Real scale = largest_element(expected.d_matrices[0]);
    for (int spin = 0; spin < 2; spin++) {
        for (std::size_t index = 0; index < expected.d_matrices[0].size(); index++) {
            EXPECT_NEAR(actual.d_matrices[spin][index], expected.d_matrices[0][index], 1e-8 * scale)
                << "channel " << spin << " element " << index;
        }
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, AngularQuadratureIsConvergedAtItsDefaultOrder) {
    /**
     * τ has the density's own LM channels, so the default order is the one a
     * GGA gets, 2 l_max + 1; r2SCAN's integrand is rougher than a GGA's through
     * its dependence on τ, worst in the pseudo branch, where the compensation
     * charge pushes τ̃ below the least the density allows. Two and four orders
     * finer must change neither the energy nor D by more than the bounds below.
     * Measured: at most 3.8e-7 Ry in the energy (copper, two orders finer) and
     * 1.2e-7 of the largest element of D (carbon), so the default order is
     * kept.
     */
    for (const auto& element : {"C", "Cu"}) {
        LibXCMetaGGAExchangeCorrelationFunctional functional(
            XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
        MetaGGAOneCenterAtomTerms atom_terms(functional);
        Fixture default_order(element, atom_terms);
        const int order = 2 * maximum_partial_wave_angular_momentum(*default_order.paw) + 1;
        const OnSiteOccupancies occupancies = physical_occupancies(default_order, 1);
        const OneCenterAtomResult at_default =
            atom_terms.compute(default_order.context, occupancies);
        const Real scale = largest_element(at_default.d_matrices[0]);

        for (int extra : {2, 4}) {
            MetaGGAOneCenterAtomTerms finer_terms(functional);
            Fixture finer(element, finer_terms, order + extra);
            const OneCenterAtomResult at_finer = finer_terms.compute(finer.context, occupancies);
            const Real energy_change = std::abs(total_energy(at_finer) - total_energy(at_default));
            Real d_change = 0.0;
            for (std::size_t index = 0; index < at_default.d_matrices[0].size(); index++)
                d_change = std::max(
                    d_change,
                    std::abs(at_finer.d_matrices[0][index] - at_default.d_matrices[0][index]));
            std::ostringstream measured;
            measured << std::scientific << energy_change << " Ry, D " << d_change / scale;
            RecordProperty(std::string(element) + "_plus_" + std::to_string(extra), measured.str());
            EXPECT_LT(energy_change, 1e-6) << element << " +" << extra;
            EXPECT_LT(d_change / scale, 1e-6) << element << " +" << extra;
        }
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, ConventionThatTakesTheCoreExchangeCorrelationOutGetsItOut) {
    /**
     * E_xc[n_c, τ_c] is what the all-electron branch gives with no valence, so
     * the option must lower that branch's energy by exactly that much and leave
     * the pseudo branch and D alone.
     */
    LibXCMetaGGAExchangeCorrelationFunctional functional(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    MetaGGAOneCenterAtomTerms atom_terms(functional);
    Fixture fixture("Si", atom_terms);
    const OnSiteOccupancies occupancies = physical_occupancies(fixture, 1);
    const OneCenterAtomResult kept = atom_terms.compute(fixture.context, occupancies);
    const OneCenterAtomResult core_alone = atom_terms.compute(
        fixture.context, OnSiteOccupancies::zeros(fixture.context.expansion.size()));

    fixture.context.convention = std::make_shared<CoreExchangeCorrelationRemovingConvention>();
    const OneCenterAtomResult taken_out = atom_terms.compute(fixture.context, occupancies);
    const Real core_energy = core_alone.energies[0].all_electron.xc_energy;
    EXPECT_GT(std::abs(core_energy), 1.0);
    EXPECT_NEAR(taken_out.energies[0].all_electron.xc_energy,
                kept.energies[0].all_electron.xc_energy - core_energy,
                1e-12 * std::abs(core_energy));
    EXPECT_EQ(taken_out.energies[0].pseudo.xc_energy, kept.energies[0].pseudo.xc_energy);
    EXPECT_EQ(taken_out.d_matrices[0], kept.d_matrices[0]);
}

TEST(MetaGGAOneCenterAtomTermsTest, DatasetWithoutCoreOrbitalsIsRefusedWhenPrepared) {
    LibXCMetaGGAExchangeCorrelationFunctional functional(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    MetaGGAOneCenterAtomTerms atom_terms(functional);
    Fixture fixture("Si", atom_terms);
    fixture.paw->core_orbitals.clear();
    try {
        atom_terms.prepare_species(fixture.context, 0);
        FAIL() << "a dataset with a core and no core orbitals was prepared";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("the core orbitals it tabulates (0 of them: {})"),
                  std::string::npos)
            << error.what();
    }
}

TEST(MetaGGAOneCenterAtomTermsTest, OccupanciesInAnotherSpinModeAreRefused) {
    LibXCMetaGGAExchangeCorrelationFunctional functional(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    MetaGGAOneCenterAtomTerms atom_terms(functional);
    Fixture fixture("Si", atom_terms);
    const OnSiteOccupancies two_channels = physical_occupancies(fixture, 2);
    EXPECT_THROW((void)atom_terms.compute(fixture.context, two_channels), std::logic_error);
}
