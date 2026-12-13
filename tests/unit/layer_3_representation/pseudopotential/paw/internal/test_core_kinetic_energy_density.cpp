/**
 * The frozen core's kinetic energy density, built from the dataset's core
 * orbitals and pseudized.
 *
 * Nothing here needs a reference code: the datasets overdetermine themselves.
 * The core orbitals must give the tabulated core density, which is what makes
 * a τ built from them trustworthy; a core that is one orbital has the least τ
 * its density allows, exactly, which checks the formula; and the pseudized
 * form is checked against the three things it is required to be.
 *
 * The tolerances were established by evaluating each identity on these three
 * datasets, not assumed.
 */

#include "layer_0_core/math/differentiation/index_space.hpp"
#include "layer_0_core/math/integration/simpson.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_3_representation/pseudopotential/init.hpp"
#include "layer_3_representation/pseudopotential/internal/core_orbital.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_3_representation/pseudopotential/paw/internal/core_kinetic_energy_density.hpp"
#include "utils/paw_dataset.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q3;
using test_support::load_paw_dataset;

namespace {

/// |∇n|²/(8n): the least kinetic energy density a density n(r) can have.
std::vector<Real> von_weizsaecker(const std::vector<Real>& density, const PawPseudopotential& paw) {
    std::vector<Real> slope =
        derivative_in_index_space(density, paw.radial_grid_derivative, paw.mesh_size);
    std::vector<Real> bound(density.size(), 0.0);
    for (int point = 0; point < paw.mesh_size; point++) {
        if (density[point] > 0.0)
            bound[point] = slope[point] * slope[point] / (8.0 * density[point]);
    }
    return bound;
}

/// Σ 2(2l + 1) |φ|²/(4π): the core density its tabulated orbitals give.
std::vector<Real> density_of_core_orbitals(const PawPseudopotential& paw) {
    std::vector<Real> density(static_cast<size_t>(paw.mesh_size), 0.0);
    for (const CoreOrbital& orbital : paw.core_orbitals) {
        const Real occupation = 2.0 * (2.0 * orbital.angular_momentum + 1.0);
        for (int point = 0; point < paw.mesh_size; point++) {
            const Real radial_function = orbital.radial_values[point] / paw.radial_grid[point];
            density[point] += occupation * radial_function * radial_function / constants::four_pi;
        }
    }
    return density;
}

/// ∫ 4π r² f(r) dr.
Real volume_integral(const std::vector<Real>& values, const PawPseudopotential& paw) {
    std::vector<Real> integrand(values.size());
    for (int point = 0; point < paw.mesh_size; point++)
        integrand[point] =
            constants::four_pi * paw.radial_grid[point] * paw.radial_grid[point] * values[point];
    return simpson_rule(integrand, paw.radial_grid_derivative, paw.mesh_size);
}

} // namespace

TEST(PawCoreKineticEnergyDensityTest, IsBuiltForEveryExampleDataset) {
    /**
     * Construction is itself the first gate: it refuses a dataset whose core
     * orbitals do not give its tabulated core density.
     */
    for (const auto& element : {"C", "Si", "Cu"}) {
        auto paw = load_paw_dataset(element);
        const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
        ASSERT_EQ(static_cast<int>(core.all_electron().size()), paw->mesh_size) << element;
        ASSERT_EQ(static_cast<int>(core.pseudized().size()), paw->mesh_size) << element;
        for (int point = 0; point < paw->mesh_size; point++) {
            EXPECT_GE(core.all_electron()[point], 0.0) << element << " point " << point;
            EXPECT_GE(core.pseudized()[point], 0.0) << element << " point " << point;
        }
    }
}

TEST(PawCoreKineticEnergyDensityTest, SingleOrbitalCoreHasTheLeastItsDensityAllows) {
    /**
     * Carbon's core is one orbital, 1s². For a single real orbital
     * τ = ½|∇φ|²·2 and n = 2φ², so τ = |∇n|²/(8n) identically: the orbital
     * formula against the density formula, with nothing shared between them
     * but the grid.
     */
    auto paw = load_paw_dataset("C");
    ASSERT_EQ(paw->core_orbitals.size(), 1u);
    const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
    const std::vector<Real>& density = paw->charge_core_all_electron.radial_values;
    const std::vector<Real> bound = von_weizsaecker(density, *paw);

    const Real peak = *std::max_element(density.begin(), density.end());
    Real worst = 0.0;
    for (int point = 4; point < paw->mesh_size - 4; point++) {
        if (density[point] < 1e-6 * peak)
            continue;
        worst = std::max(worst, std::abs(core.all_electron()[point] - bound[point]) / bound[point]);
    }
    /**
     * Measured: 7.3e-6 at the worst point, in the tail, where the tabulated
     * density and the orbital's part ways in their last digits; the integrals
     * agree ten times better. A wrong factor would show as an error of order one.
     */
    EXPECT_LT(worst, 2e-5);
    EXPECT_NEAR(
        volume_integral(core.all_electron(), *paw) / volume_integral(bound, *paw), 1.0, 1e-7);
}

TEST(PawCoreKineticEnergyDensityTest, ManyOrbitalCoreExceedsTheLeastItsDensityAllows) {
    /**
     * Silicon's core is 1s2s2p. Its τ lies above the von Weizsäcker value
     * everywhere and well above it in total, which is why the core's τ cannot
     * be taken from the core density.
     */
    auto paw = load_paw_dataset("Si");
    ASSERT_EQ(paw->core_orbitals.size(), 3u);
    const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
    const std::vector<Real>& density = paw->charge_core_all_electron.radial_values;
    const std::vector<Real> bound = von_weizsaecker(density, *paw);

    const Real peak = *std::max_element(density.begin(), density.end());
    for (int point = 4; point < paw->mesh_size - 4; point++) {
        if (density[point] < 1e-6 * peak)
            continue;
        EXPECT_GE(core.all_electron()[point], bound[point] * (1.0 - 1e-6)) << "point " << point;
    }
    const Real share = volume_integral(bound, *paw) / volume_integral(core.all_electron(), *paw);
    EXPECT_GT(share, 0.60);
    EXPECT_LT(share, 0.70);
}

TEST(PawCoreKineticEnergyDensityTest, PseudizedIsTheAllElectronBeyondTheMatchingRadius) {
    for (const auto& element : {"C", "Si", "Cu"}) {
        auto paw = load_paw_dataset(element);
        const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
        const int matching = core.matching_index();
        ASSERT_GT(matching, 4) << element;
        ASSERT_LT(matching, paw->augmentation_cutoff_radius_index) << element;
        for (int point = matching; point < paw->mesh_size; point++)
            EXPECT_EQ(core.pseudized()[point], core.all_electron()[point])
                << element << " point " << point;

        /**
         * Just inside, the pseudized τ is the pseudized density times the
         * all-electron kinetic energy per electron, continued with its slope
         * and curvature: no step and no kink of its own. So over the first six
         * points inside, the ratio of the two per-electron values stays what it
         * is at the matching radius. A slope wrong by a tenth would move it by
         * 5e-4 for carbon, and a curvature wrong by its own size by 1.3e-4.
         *
         * The per-electron value of the all-electron core is taken against the
         * orbitals' own density, as the construction takes it. At the matching
         * radius it is taken against the tabulated one, which is what makes τ̃
         * continuous there; the two densities differ by parts in 10⁶ in
         * copper's tail, and that constant is the ratio's value.
         */
        std::vector<Real> pseudized_density = paw->charge_core.radial_values;
        pseudized_density.resize(paw->mesh_size, 0.0);
        const std::vector<Real> orbital_density = density_of_core_orbitals(*paw);
        const Real at_matching_radius =
            orbital_density[matching] / paw->charge_core_all_electron.radial_values[matching];
        for (int point = matching - 6; point < matching; point++) {
            const Real pseudized_per_electron = core.pseudized()[point] / pseudized_density[point];
            const Real all_electron_per_electron =
                core.all_electron()[point] / orbital_density[point];
            EXPECT_NEAR(
                pseudized_per_electron / all_electron_per_electron, at_matching_radius, 1e-4)
                << element << " point " << point;
        }
    }
}

TEST(PawCoreKineticEnergyDensityTest, PseudizedCoreIsSmoothAndAboveItsOwnLeast) {
    /**
     * Inside the matching radius the pseudized τ is the pseudized density
     * times a slowly varying kinetic energy per electron. It must stay above
     * the least the pseudized density allows -- a state with τ below that is
     * outside what a meta-GGA was written for -- and hold far less kinetic
     * energy than the true core, which is the point of pseudizing it.
     */
    for (const auto& element : {"C", "Si", "Cu"}) {
        auto paw = load_paw_dataset(element);
        const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
        std::vector<Real> pseudized_density = paw->charge_core.radial_values;
        pseudized_density.resize(paw->mesh_size, 0.0);
        const std::vector<Real> bound = von_weizsaecker(pseudized_density, *paw);
        for (int point = 4; point < core.matching_index(); point++) {
            EXPECT_GT(core.pseudized()[point], bound[point]) << element << " point " << point;
            const Real per_electron = core.pseudized()[point] / pseudized_density[point];
            const Real next_per_electron =
                core.pseudized()[point + 1] / pseudized_density[point + 1];
            EXPECT_NEAR(next_per_electron / per_electron, 1.0, 1e-2)
                << element << " point " << point;
        }
        // Carbon keeps the largest share, 26%; silicon 4% and copper 0.1%.
        EXPECT_LT(volume_integral(core.pseudized(), *paw),
                  0.5 * volume_integral(core.all_electron(), *paw))
            << element;
    }
}

TEST(PawCoreKineticEnergyDensityTest, CoreWithoutTabulatedOrbitalsIsRefused) {
    auto paw = load_paw_dataset("Si");
    paw->core_orbitals.clear();
    try {
        const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
        FAIL() << "a core with no tabulated orbitals was accepted";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("Si"), std::string::npos) << message;
        EXPECT_NE(message.find("the core orbitals it tabulates (0 of them: {})"), std::string::npos)
            << message;
    }
}

TEST(PawCoreKineticEnergyDensityTest, OrbitalsThatDoNotGiveTheCoreDensityAreRefused) {
    auto paw = load_paw_dataset("Si");
    paw->core_orbitals.pop_back();
    try {
        const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
        FAIL() << "core orbitals missing a shell were accepted";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("the core orbitals it tabulates (2 of them: {1s, 2s})"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("give a density that differs from it by"), std::string::npos)
            << message;
    }
}

TEST(PawCoreKineticEnergyDensityTest, NoCoreGivesNone) {
    // Neither an all-electron core nor a pseudized one: nothing to build, and nothing refused.
    auto paw = load_paw_dataset("Si");
    paw->core_orbitals.clear();
    std::fill(paw->charge_core_all_electron.radial_values.begin(),
              paw->charge_core_all_electron.radial_values.end(),
              0.0);
    std::fill(paw->charge_core.radial_values.begin(), paw->charge_core.radial_values.end(), 0.0);
    const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
    for (int point = 0; point < paw->mesh_size; point++) {
        EXPECT_EQ(core.all_electron()[point], 0.0);
        EXPECT_EQ(core.pseudized()[point], 0.0);
    }
    EXPECT_EQ(core.matching_index(), paw->mesh_size);
}

TEST(PawCoreKineticEnergyDensityTest, PseudizedCoreWithNoCoreToStandForIsRefused) {
    // A pseudized core that pseudizes nothing contradicts itself: there is no τ to continue.
    auto paw = load_paw_dataset("Si");
    paw->core_orbitals.clear();
    std::fill(paw->charge_core_all_electron.radial_values.begin(),
              paw->charge_core_all_electron.radial_values.end(),
              0.0);
    try {
        const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
        FAIL() << "a pseudized core with no all-electron core was accepted";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("no all-electron core for it to stand for"), std::string::npos)
            << message;
    }
}

TEST(PawCoreKineticEnergyDensityTest, IsTheClosedShellsTauOfHydrogenicOrbitals) {
    /**
     * A 1s and a 2p shell of one nuclear charge Z, whose τ is known in closed
     * form, on a logarithmic mesh of the kind datasets use, with no pseudized
     * core. With R₁₀ = 2Z^{3/2} e^{−Zr} and R₂₁ = A r e^{−Zr/2},
     * A = Z^{5/2}/(2√6), the closed shells' τ = Σ 2(2l + 1)/(4π) ½ [R'² +
     * l(l + 1) R²/r²] is
     *
     *     4π τ = Z² R₁₀² + 3 A² e^{−Zr} [(1 − Zr/2)² + 2].
     */
    constexpr Real nuclear_charge = 4.0;
    constexpr int mesh_size = 1000;
    constexpr Real minimum_exponent = -7.0;
    constexpr Real step = 0.0125;
    Pseudopotential atom;
    atom.element = "Be";
    atom.mesh_size = mesh_size;
    atom.radial_grid.resize(mesh_size);
    atom.radial_grid_derivative.resize(mesh_size);
    const Real one_s_norm = 2.0 * std::pow(nuclear_charge, 1.5);
    const Real two_p_norm = std::pow(nuclear_charge, 2.5) / (2.0 * std::sqrt(6.0));
    std::vector<CoreOrbital> orbitals = {{1, 0, std::vector<Real>(mesh_size)},
                                         {2, 1, std::vector<Real>(mesh_size)}};
    std::vector<Real> density(mesh_size);
    std::vector<Real> expected(mesh_size);
    for (int point = 0; point < mesh_size; point++) {
        const Real radius = std::exp(minimum_exponent + step * point) / nuclear_charge;
        atom.radial_grid[point] = radius;
        atom.radial_grid_derivative[point] = step * radius;
        const Real one_s = one_s_norm * std::exp(-nuclear_charge * radius);
        const Real two_p = two_p_norm * radius * std::exp(-0.5 * nuclear_charge * radius);
        orbitals[0].radial_values[point] = radius * one_s;
        orbitals[1].radial_values[point] = radius * two_p;
        density[point] = (2.0 * one_s * one_s + 6.0 * two_p * two_p) / constants::four_pi;
        const Real two_p_factor = 1.0 - 0.5 * nuclear_charge * radius;
        expected[point] = (nuclear_charge * nuclear_charge * one_s * one_s +
                           3.0 * two_p_norm * two_p_norm * std::exp(-nuclear_charge * radius) *
                               (two_p_factor * two_p_factor + 2.0)) /
                          constants::four_pi;
    }

    const PawCoreKineticEnergyDensity core(atom, orbitals, density);
    const Real largest = *std::max_element(expected.begin(), expected.end());
    Real worst_inside = 0.0;
    Real worst_at_the_ends = 0.0;
    for (int point = 0; point < mesh_size; point++) {
        const Real error = std::abs(core.all_electron()[point] - expected[point]);
        Real& worst = (point < 2 || point >= mesh_size - 2) ? worst_at_the_ends : worst_inside;
        worst = std::max(worst, error);
    }
    /**
     * The derivative of u is fourth order in the step, the rest closed form.
     * The error is largest at the origin, where τ is: there s = u' − u/r
     * vanishes while u' and u/r do not, so the error of u' counts against a
     * small difference. Measured 1.7e-6 of the largest τ inside, and 9.7e-6 at
     * the first point, whose one-sided stencil errs six times as much.
     */
    EXPECT_LT(worst_inside / largest, 5e-6) << "worst " << worst_inside << " of " << largest;
    EXPECT_LT(worst_at_the_ends / largest, 2e-5)
        << "worst " << worst_at_the_ends << " of " << largest;
    EXPECT_EQ(core.matching_index(), mesh_size);
    for (int point = 0; point < mesh_size; point++)
        EXPECT_EQ(core.pseudized()[point], 0.0) << "point " << point;
}

TEST(PawCoreKineticEnergyDensityTest, MeshStartingAtTheOriginIsRefusedRatherThanPassed) {
    /**
     * The orbitals' density is u²/r², which a mesh with a point at r = 0 makes
     * 0/0 there: the deviation from the core density is then not a number, and
     * a test written as "deviation > tolerance" would pass it.
     */
    constexpr Real nuclear_charge = 3.0;
    constexpr int mesh_size = 600;
    Pseudopotential atom;
    atom.element = "Li";
    atom.mesh_size = mesh_size;
    atom.radial_grid.resize(mesh_size);
    atom.radial_grid_derivative.resize(mesh_size);
    std::vector<CoreOrbital> orbitals = {{1, 0, std::vector<Real>(mesh_size)}};
    std::vector<Real> density(mesh_size);
    for (int point = 0; point < mesh_size; point++) {
        const Real logarithmic = std::exp(-7.0 + 0.0125 * point) / nuclear_charge;
        const Real radius = point == 0 ? 0.0 : logarithmic;
        atom.radial_grid[point] = radius;
        atom.radial_grid_derivative[point] = 0.0125 * logarithmic;
        const Real one_s = 2.0 * std::pow(nuclear_charge, 1.5) * std::exp(-nuclear_charge * radius);
        orbitals[0].radial_values[point] = radius * one_s;
        density[point] = 2.0 * one_s * one_s / constants::four_pi;
    }
    try {
        const PawCoreKineticEnergyDensity core(atom, orbitals, density);
        FAIL() << "a mesh starting at r = 0 gave a core τ";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("The PAW dataset for Li"), std::string::npos) << message;
        EXPECT_NE(message.find("give a density that differs from it by"), std::string::npos)
            << message;
    }
}

TEST(PawCoreKineticEnergyDensityTest, PseudizedHydrogenicOneSCoreIsItsDensityTimesHalfZSquared) {
    /**
     * The continuation pinned to a known answer. A 1s² core of charge Z has
     * τ = Z² R²/(4π) and n = 2R²/(4π), so its kinetic energy per electron
     * q = τ/n is Z²/2 at every radius: ln q has no slope and no curvature, the
     * continuation keeps q, and τ̃_c must be ñ_c Z²/2 inside the matching
     * radius, for any pseudized core ñ_c, and τ_c from there out.
     */
    constexpr Real nuclear_charge = 3.0;
    constexpr int mesh_size = 1000;
    constexpr int matching_point = 520;
    Pseudopotential atom;
    atom.element = "Li";
    atom.mesh_size = mesh_size;
    atom.radial_grid.resize(mesh_size);
    atom.radial_grid_derivative.resize(mesh_size);
    std::vector<CoreOrbital> orbitals = {{1, 0, std::vector<Real>(mesh_size)}};
    std::vector<Real> density(mesh_size);
    for (int point = 0; point < mesh_size; point++) {
        const Real radius = std::exp(-7.0 + 0.0125 * point) / nuclear_charge;
        atom.radial_grid[point] = radius;
        atom.radial_grid_derivative[point] = 0.0125 * radius;
        const Real one_s = 2.0 * std::pow(nuclear_charge, 1.5) * std::exp(-nuclear_charge * radius);
        orbitals[0].radial_values[point] = radius * one_s;
        density[point] = 2.0 * one_s * one_s / constants::four_pi;
    }
    // ñ_c: the core density from the matching point out, a smooth cap of it inside.
    const Real matching_radius = atom.radial_grid[matching_point];
    atom.charge_core.radial_values = density;
    for (int point = 0; point < matching_point; point++) {
        const Real ratio = atom.radial_grid[point] / matching_radius;
        atom.charge_core.radial_values[point] =
            density[matching_point] * (1.5 - 0.5 * ratio * ratio);
    }

    const PawCoreKineticEnergyDensity core(atom, orbitals, density);
    ASSERT_EQ(core.matching_index(), matching_point);
    const Real half_charge_squared = 0.5 * nuclear_charge * nuclear_charge;
    Real worst = 0.0;
    for (int point = 0; point < matching_point; point++) {
        const Real expected = atom.charge_core.radial_values[point] * half_charge_squared;
        worst = std::max(worst, std::abs(core.pseudized()[point] / expected - 1.0));
    }
    // The continuation reads q off τ_c, whose derivative is fourth order in the step.
    EXPECT_LT(worst, 1e-7) << "largest relative error " << worst;
    for (int point = matching_point; point < mesh_size; point++)
        EXPECT_EQ(core.pseudized()[point], core.all_electron()[point]) << "point " << point;
}

TEST(PawCoreKineticEnergyDensityTest, NoPseudizedCoreDensityGivesNoPseudizedForm) {
    auto paw = load_paw_dataset("Si");
    std::fill(paw->charge_core.radial_values.begin(), paw->charge_core.radial_values.end(), 0.0);
    const PawCoreKineticEnergyDensity core = paw->core_kinetic_energy_density();
    Real largest_all_electron = 0.0;
    for (int point = 0; point < paw->mesh_size; point++) {
        EXPECT_EQ(core.pseudized()[point], 0.0);
        largest_all_electron = std::max(largest_all_electron, core.all_electron()[point]);
    }
    EXPECT_GT(largest_all_electron, 0.0);
    EXPECT_EQ(core.matching_index(), paw->mesh_size);
}
