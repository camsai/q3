#pragma once

/**
 * PawCoreKineticEnergyDensity — the kinetic energy density of a PAW dataset's
 * frozen core, all-electron and pseudized.
 *
 * A functional that reads τ reads the core's as well, exactly as a functional
 * of the density reads the core density: on the one-center grids as the
 * all-electron τ_c(r), and on the plane-wave grid, where the all-electron core
 * cannot be represented, as a pseudized τ̃_c(r) (Sun, Marsman, Csonka,
 * Ruzsinszky, Hao, Kim, Kresse & Perdew, Phys. Rev. B 84, 035117 (2011)). The
 * density does not determine τ_c: for silicon's 1s2s2p core the least a
 * density of that shape can have, |∇n_c|²/(8 n_c), is 65% of it.
 *
 * **The all-electron τ_c comes from the dataset's core orbitals.** For a closed
 * shell of angular momentum l with radial function R(r) = u(r)/r,
 *
 *     τ_shell(r) = 2(2l + 1)/(4π) · ½ [ R'(r)² + l(l + 1) R(r)²/r² ],
 *
 * which is spherical because the shell is full. The orbitals are trusted only
 * as far as the dataset lets them be checked: summed the same way they must
 * give the tabulated all-electron core density, so a dataset whose orbitals do
 * not is refused, and so is one that has a core and tabulates no orbitals,
 * whose orbitals then give no density at all.
 *
 * **The pseudized τ̃_c is built here, because no UPF file holds one.** Formats
 * that do tabulate the pair exist (PAW-XML's ae_core_kinetic_energy_density
 * and pseudo_core_kinetic_energy_density); UPF is not one of them. PAW
 * leaves it free where the plane-wave term and the pseudo one-center term
 * cancel, inside the augmentation sphere. The construction pairs it with the
 * dataset's own pseudized core density ñ_c:
 *
 *     r ≥ r_m:  τ̃_c(r) = τ_c(r)
 *     r < r_m:  τ̃_c(r) = ñ_c(r) · q̃(r),   q̃(r) = exp(a + b r² + c r⁴)
 *
 * where r_m is the radius beyond which the dataset's ñ_c is its all-electron
 * n_c (for the example datasets it lies inside the augmentation sphere, which
 * their tests check), and q̃ continues q(r) = τ_c(r)/n_c(r), the core's
 * kinetic energy per electron, with its value, slope and curvature at r_m. q
 * varies slowly: over the pseudized region q̃ rises by 8% for carbon, 12% for
 * silicon and 6% for copper, while the densities change by orders of
 * magnitude. So τ̃_c is as smooth as the pseudized density the dataset was made
 * with, is non-negative wherever ñ_c is, and gives the pseudized core the
 * kinetic energy per electron the true core has where the two meet. A dataset
 * with no pseudized core gets no τ̃_c: τ with no density under it is not a
 * state any functional was written for.
 *
 * Values are in the Hartree convention τ = ½ Σ |∇φ|², per bohr³, the one Q3's
 * τ is in everywhere, and are true densities, not r-weighted.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_0_core/math/differentiation/radial_function_slope.hpp"
#include "layer_0_core/math/integration/simpson.hpp"
#include "layer_0_core/math/least_squares_parabola.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/init.hpp"
#include "layer_3_representation/pseudopotential/internal/core_orbital.hpp"

namespace q3 {

/// τ_c(r) of a PAW dataset's frozen core and its pseudized form τ̃_c(r).
class PawCoreKineticEnergyDensity {
  public:
    /**
     * Builds both for the dataset `pseudopotential`, whose radial grid and
     * pseudized core density are read, from its frozen core's orbitals
     * `core_orbitals` and its all-electron core density
     * `core_density_all_electron`. The last two are fields of the PAW dataset,
     * and are passed beside it rather than read from it because the PAW
     * dataset's header includes this one, to answer for its own core τ: this
     * class can name the base Pseudopotential only. Refuses, naming the
     * element and the reason,
     * a dataset whose core orbitals do not give its tabulated core density
     * (none tabulated, for a dataset with a core, included), and one whose
     * pseudized core cannot be matched to its all-electron core.
     */
    PawCoreKineticEnergyDensity(const Pseudopotential& pseudopotential,
                                const std::vector<CoreOrbital>& core_orbitals,
                                const std::vector<Real>& core_density_all_electron)
        : mesh_size_(pseudopotential.mesh_size)
        , all_electron_(static_cast<std::size_t>(pseudopotential.mesh_size), 0.0)
        , pseudized_(static_cast<std::size_t>(pseudopotential.mesh_size), 0.0)
        , matching_index_(pseudopotential.mesh_size) {
        const std::vector<Real> core_density =
            pseudopotential.on_radial_mesh(core_density_all_electron);
        std::vector<std::vector<Real>> orbital_values;
        orbital_values.reserve(core_orbitals.size());
        for (const CoreOrbital& orbital : core_orbitals) {
            orbital_values.push_back(pseudopotential.on_radial_mesh(orbital.radial_values));
        }
        const std::vector<Real> orbital_density =
            density_of(core_orbitals, orbital_values, pseudopotential);
        ensure_orbitals_give_the_core_density(
            pseudopotential, core_orbitals, orbital_density, core_density);
        build_all_electron(pseudopotential, core_orbitals, orbital_values);
        build_pseudized(pseudopotential, core_density, orbital_density);
    }

    /**
     * Why the core τ of a dataset cannot be built, as the construction itself
     * would say it; none when it can. Answered by building it, so that the
     * answer cannot drift from the construction's own checks.
     */
    [[nodiscard]] static std::optional<std::string>
    refusal(const Pseudopotential& pseudopotential,
            const std::vector<CoreOrbital>& core_orbitals,
            const std::vector<Real>& core_density_all_electron) {
        try {
            (void)PawCoreKineticEnergyDensity(
                pseudopotential, core_orbitals, core_density_all_electron);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::nullopt;
    }

    /// τ_c(r) on the dataset's radial grid.
    [[nodiscard]] const std::vector<Real>& all_electron() const {
        return all_electron_;
    }

    /// τ̃_c(r) on the dataset's radial grid; zero where the dataset has no pseudized core.
    [[nodiscard]] const std::vector<Real>& pseudized() const {
        return pseudized_;
    }

    /**
     * The first radial point from which τ̃_c is τ_c; the mesh size when the
     * dataset has no pseudized core, and so no τ̃_c.
     */
    [[nodiscard]] int matching_index() const {
        return matching_index_;
    }

  private:
    /**
     * The largest share of the core charge by which the density of the core
     * orbitals may differ from the tabulated one, as ∫|n_orbitals − n_c| over
     * ∫n_c. The three datasets in examples/ are at 4e-8 to 2e-6.
     */
    static constexpr Real core_density_tolerance = 1e-4;
    /// A core holding fewer electrons than this is no core.
    static constexpr Real negligible_core_charge = 1e-8;
    /// ñ_c is n_c where they differ by less than this share of n_c.
    static constexpr Real matching_tolerance = 1e-8;
    /// A core density below this is taken as zero when the matching radius is looked for.
    static constexpr Real density_floor = 1e-12;
    /// Radial points on each side of r_m that the fit of ln q reads.
    static constexpr int fit_half_width = 12;
    /// Fewer points than this with a core under them do not determine a parabola.
    static constexpr int minimum_fit_points = 7;

    /// ∫ 4π r² n(r) dr.
    [[nodiscard]] Real charge_of(const std::vector<Real>& density,
                                 const Pseudopotential& pseudopotential) const {
        std::vector<Real> integrand(static_cast<std::size_t>(mesh_size_));
        for (int point = 0; point < mesh_size_; point++) {
            const Real radius = pseudopotential.radial_grid[point];
            integrand[point] = constants::four_pi * radius * radius * density[point];
        }
        return simpson_rule(integrand, pseudopotential.radial_grid_derivative, mesh_size_);
    }

    /// Electrons in the closed shell of `orbital`.
    [[nodiscard]] static Real shell_occupation(const CoreOrbital& orbital) {
        return 2.0 * (2.0 * orbital.angular_momentum + 1.0);
    }

    /// n(r) = Σ_shells 2(2l + 1) u(r)²/(4π r²) of the core orbitals, on the mesh.
    [[nodiscard]] std::vector<Real> density_of(const std::vector<CoreOrbital>& core_orbitals,
                                               const std::vector<std::vector<Real>>& orbital_values,
                                               const Pseudopotential& pseudopotential) const {
        std::vector<Real> density(static_cast<std::size_t>(mesh_size_), 0.0);
        for (int point = 0; point < mesh_size_; point++) {
            Real shells = 0.0;
            for (std::size_t orbital = 0; orbital < core_orbitals.size(); orbital++) {
                const Real amplitude = orbital_values[orbital][point];
                shells += shell_occupation(core_orbitals[orbital]) * amplitude * amplitude;
            }
            const Real radius = pseudopotential.radial_grid[point];
            density[point] = shells / (constants::four_pi * radius * radius);
        }
        return density;
    }

    /**
     * Refuse orbitals whose density is not the tabulated core density: one
     * test, ∫ 4π r² |n_orbitals − n_c| against the core charge, which refuses
     * a core with no orbitals as well, since their density is then zero, and
     * passes a dataset with neither. Written so that a deviation that is not a
     * number, as a mesh starting at r = 0 would give, refuses rather than
     * passes.
     */
    void ensure_orbitals_give_the_core_density(const Pseudopotential& pseudopotential,
                                               const std::vector<CoreOrbital>& core_orbitals,
                                               const std::vector<Real>& orbital_density,
                                               const std::vector<Real>& core_density) const {
        std::vector<Real> difference(static_cast<std::size_t>(mesh_size_), 0.0);
        for (int point = 0; point < mesh_size_; point++) {
            difference[point] = std::abs(orbital_density[point] - core_density[point]);
        }
        const Real core_charge = charge_of(core_density, pseudopotential);
        const Real deviation = charge_of(difference, pseudopotential);
        if (!(deviation <= core_density_tolerance * core_charge + negligible_core_charge)) {
            throw std::runtime_error(
                "The PAW dataset for " + pseudopotential.element + " has a frozen core of " +
                std::to_string(core_charge) + " electrons, and the core orbitals it tabulates (" +
                std::to_string(core_orbitals.size()) + " of them: {" + shell_names(core_orbitals) +
                "}), taken as closed shells, give a density that differs from it by " +
                std::to_string(deviation) +
                " electrons. The core's kinetic energy density is built from those orbitals, "
                "and a functional that reads the kinetic energy density needs it: use a "
                "dataset that tabulates its core orbitals, the shells its core is made of.");
        }
    }

    /// The shells of `core_orbitals` by n and l, "1s, 2s, 2p", as a message names them.
    [[nodiscard]] static std::string shell_names(const std::vector<CoreOrbital>& core_orbitals) {
        const std::string letters = "spdfghik";
        std::string names;
        for (const CoreOrbital& orbital : core_orbitals) {
            const auto angular_momentum = static_cast<std::size_t>(orbital.angular_momentum);
            names += (names.empty() ? "" : ", ") +
                     std::to_string(orbital.principal_quantum_number) +
                     (angular_momentum < letters.size()
                          ? letters.substr(angular_momentum, 1)
                          : "(l = " + std::to_string(angular_momentum) + ")");
        }
        return names;
    }

    /**
     * τ_c(r) from the core orbitals: each closed shell adds
     * 2(2l + 1)/(4π) · ½ [R'² + l(l + 1) R²/r²], with R = u/r and R' from the
     * slope s = u' − u/r = r R' (radial_function_slope()).
     */
    void build_all_electron(const Pseudopotential& pseudopotential,
                            const std::vector<CoreOrbital>& core_orbitals,
                            const std::vector<std::vector<Real>>& orbital_values) {
        for (std::size_t orbital = 0; orbital < core_orbitals.size(); orbital++) {
            const std::vector<Real>& values = orbital_values[orbital];
            // s = u' − u/r = r R', with R = u/r.
            const std::vector<Real> slope =
                radial_function_slope(values,
                                      pseudopotential.radial_grid,
                                      pseudopotential.radial_grid_derivative,
                                      mesh_size_);
            const Real weight = shell_occupation(core_orbitals[orbital]) / constants::four_pi * 0.5;
            const int angular_momentum = core_orbitals[orbital].angular_momentum;
            const Real centrifugal = static_cast<Real>(angular_momentum * (angular_momentum + 1));
            for (int point = 0; point < mesh_size_; point++) {
                const Real radius = pseudopotential.radial_grid[point];
                const Real radial_function_derivative = slope[point] / radius;
                const Real radial_function = values[point] / radius;
                all_electron_[point] +=
                    weight * (radial_function_derivative * radial_function_derivative +
                              centrifugal * radial_function * radial_function / (radius * radius));
            }
        }
    }

    /**
     * The first point from which ñ_c is n_c, among the points where a core is
     * present: the radius r_m beyond which τ̃_c is τ_c.
     */
    [[nodiscard]] int first_matching_point(const std::vector<Real>& pseudized_density,
                                           const std::vector<Real>& core_density) const {
        int matching_point = 0;
        for (int point = 0; point < mesh_size_; point++) {
            if (core_density[point] > density_floor &&
                std::abs(pseudized_density[point] - core_density[point]) >
                    matching_tolerance * core_density[point]) {
                matching_point = point + 1;
            }
        }
        return matching_point;
    }

    /**
     * τ̃_c(r): τ_c from the matching radius r_m outwards, and inside it the
     * dataset's pseudized core density times the continued kinetic energy per
     * electron (the file comment states the construction). Nothing for a
     * dataset without a pseudized core. Refuses a pseudized core with no
     * all-electron core under it, and one that does not meet the all-electron
     * core where that core is still present.
     */
    void build_pseudized(const Pseudopotential& pseudopotential,
                         const std::vector<Real>& core_density,
                         const std::vector<Real>& orbital_density) {
        const std::vector<Real> pseudized_density =
            pseudopotential.on_radial_mesh(pseudopotential.charge_core.radial_values);
        const Real pseudized_charge = charge_of(pseudized_density, pseudopotential);
        if (!(pseudized_charge > negligible_core_charge)) {
            return;
        }
        if (!(charge_of(core_density, pseudopotential) > negligible_core_charge)) {
            throw std::runtime_error(
                "The PAW dataset for " + pseudopotential.element + " has a pseudized core of " +
                std::to_string(pseudized_charge) +
                " electrons and no all-electron core for it to stand for, so its core kinetic "
                "energy density cannot be pseudized to match.");
        }
        matching_index_ = first_matching_point(pseudized_density, core_density);
        for (int point = matching_index_; point < mesh_size_; point++) {
            pseudized_[point] = all_electron_[point];
        }
        if (matching_index_ == 0) {
            return;
        }
        if (matching_index_ >= mesh_size_ || !(core_density[matching_index_] > density_floor) ||
            !(all_electron_[matching_index_] > 0.0)) {
            throw std::runtime_error(
                "The pseudized core density of the PAW dataset for " + pseudopotential.element +
                " does not meet its all-electron core density where the core is still present, "
                "so the core kinetic energy density cannot be pseudized to match.");
        }

        const std::array<Real, 3> fit = fit_energy_per_electron_at_matching_radius(
            pseudopotential, core_density, orbital_density);
        continue_inside_matching_radius(pseudopotential, pseudized_density, fit[0], fit[1], fit[2]);
    }

    /**
     * The slope and curvature of ln q at r_m, q = τ_c/n_c, from a
     * least-squares parabola through the points within `fit_half_width` of
     * it, on both sides: q is made of all-electron quantities, which are
     * smooth through r_m.
     *
     * Not from differences of neighbouring points. A dataset's tables are
     * smooth to parts in 10⁷ and no better (copper's were put on this grid
     * by interpolation), and a second difference on a grid this fine
     * multiplies that by 10⁴ to 10⁵: the curvature of copper's ln q taken
     * that way was wrong by as much as its own size, changing with the last
     * digits of the file. The fit averages the noise over the window. Its
     * slope does not move with the window (within 2% between 6, 12 and 24
     * points a side on the three example datasets); its curvature is that
     * of the window rather than of the point, 8% below the 6-point value
     * for carbon, which moves τ̃_c at the origin by 0.2%: well inside the
     * freedom PAW leaves there.
     *
     * The density under τ_c is the orbitals' own, so that numerator and
     * denominator come from the same functions.
     *
     * Returns {ln q(r_m), its slope, its curvature}, the value taken against
     * the tabulated core density `core_density`, since the tabulated densities
     * are what meet at r_m. Refuses a core that runs out too close to r_m for
     * the window to determine a parabola.
     */
    [[nodiscard]] std::array<Real, 3>
    fit_energy_per_electron_at_matching_radius(const Pseudopotential& pseudopotential,
                                               const std::vector<Real>& core_density,
                                               const std::vector<Real>& orbital_density) const {
        const Real radius = pseudopotential.radial_grid[matching_index_];
        const int first_point = std::max(0, matching_index_ - fit_half_width);
        const int last_point = std::min(mesh_size_ - 1, matching_index_ + fit_half_width);
        const Real window = std::max(radius - pseudopotential.radial_grid[first_point],
                                     pseudopotential.radial_grid[last_point] - radius);
        const Real reference =
            std::log(all_electron_[matching_index_] / core_density[matching_index_]);
        // ln q − reference against z = (r − r_m)/window in [−1, 1], where a core is under it.
        std::vector<Real> scaled_radii;
        std::vector<Real> logarithm_residuals;
        for (int point = first_point; point <= last_point; point++) {
            if (!(orbital_density[point] > density_floor) || !(all_electron_[point] > 0.0)) {
                continue;
            }
            scaled_radii.push_back((pseudopotential.radial_grid[point] - radius) / window);
            logarithm_residuals.push_back(std::log(all_electron_[point] / orbital_density[point]) -
                                          reference);
        }
        if (static_cast<int>(scaled_radii.size()) < minimum_fit_points) {
            throw std::runtime_error(
                "The core of the PAW dataset for " + pseudopotential.element +
                " runs out too close to the radius where its pseudized core density meets the "
                "all-electron one for the core kinetic energy density to be pseudized to match.");
        }
        const std::array<Real, 3> coefficients =
            fit_least_squares_parabola(scaled_radii, logarithm_residuals);
        const Real slope = coefficients[1] / window;
        const Real curvature = 2.0 * coefficients[2] / (window * window);
        return {reference, slope, curvature};
    }

    /**
     * τ̃_c inside r_m: ñ_c(r) · exp(a + b r² + c r⁴), the continuation of the
     * core's kinetic energy per electron that has the value `reference` (as a
     * logarithm), the slope `slope` and the curvature `curvature` at r_m, which
     * makes τ̃_c continuous there with the tabulated densities.
     */
    void continue_inside_matching_radius(const Pseudopotential& pseudopotential,
                                         const std::vector<Real>& pseudized_density,
                                         Real reference,
                                         Real slope,
                                         Real curvature) {
        const Real radius = pseudopotential.radial_grid[matching_index_];
        const Real radius_squared = radius * radius;
        const Real quartic = (curvature - slope / radius) / (8.0 * radius_squared);
        const Real quadratic = slope / (2.0 * radius) - 2.0 * quartic * radius_squared;
        const Real constant =
            reference - quadratic * radius_squared - quartic * radius_squared * radius_squared;
        for (int point = 0; point < matching_index_; point++) {
            const Real point_radius_squared =
                pseudopotential.radial_grid[point] * pseudopotential.radial_grid[point];
            pseudized_[point] = pseudized_density[point] *
                                std::exp(constant + quadratic * point_radius_squared +
                                         quartic * point_radius_squared * point_radius_squared);
        }
    }

    int mesh_size_;
    std::vector<Real> all_electron_;
    std::vector<Real> pseudized_;
    int matching_index_;
};

} // namespace q3
