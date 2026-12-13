#pragma once

/**
 * SpeciesOneCenterContext — what the one-center terms keep for one PAW species.
 *
 * Everything that depends on the dataset and not on the occupancies: the
 * channel expansion, the Gaunt table, the angular quadrature with the harmonics
 * tabulated on it, and how the dataset's one-center numbers are referenced. It
 * is built once per species when a run starts, and every atom of the species
 * reads it at every SCF step, from several threads at once.
 *
 * The angular tables are filled by the run's OneCenterAtomTerms, through
 * build_angular_tables() and build_harmonic_gradients(), because how fine the
 * quadrature must be and whether the harmonics' gradients are needed depend on
 * the kind of functional evaluated on it.
 */

#include <array>
#include <memory>
#include <vector>

#include "layer_0_core/math/spherical/coefficients.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/paw/one_center/angular_grid.hpp"
#include "layer_4_computation/paw/one_center/convention/init.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"
#include "layer_4_computation/paw/one_center/gradient.hpp"

namespace q3 {
namespace paw_one_center {

/// Everything reusable across SCF steps for one species.
struct SpeciesOneCenterContext {
    /// The species' dataset, borrowed from the run's pseudopotential set.
    const PawPseudopotential* pseudopotential{nullptr};
    /// The dataset's radial channels expanded over m: one entry per projector (l, m).
    ChannelExpansion expansion;
    /// The Gaunt coefficients that couple pairs of those channels to the density's LM.
    GauntCoefficientTable gaunt;
    /// The points and weights of the angular quadrature.
    std::vector<AngularPoint> angular_grid;
    /// Y_LM at every quadrature point, [point][LM].
    std::vector<std::vector<Real>> harmonics;
    /**
     * The tangential gradients ∇_Ω Y_LM there, [point][LM][xyz]; empty unless
     * the run's one-center terms differentiate on the sphere.
     */
    std::vector<std::vector<std::array<Real, 3>>> harmonic_gradients;

    /**
     * How this dataset's one-center numbers are referenced. Owned per species
     * because it caches that species' reference state.
     */
    std::shared_ptr<PawOneCenterConvention> convention;

    /// The number of projector channels of the species, m included.
    [[nodiscard]] int number_of_channels() const {
        return expansion.size();
    }

    /// The angular quadrature of `order`, and every density Y_LM tabulated on it.
    void build_angular_tables(int order) {
        angular_grid = build_angular_grid(order);
        harmonics = tabulate_harmonics(angular_grid, density_lm_count(*pseudopotential));
    }

    /// The harmonics' tangential gradients on that quadrature, for a functional of the gradient.
    void build_harmonic_gradients() {
        harmonic_gradients =
            tabulate_harmonic_gradients(angular_grid, density_lm_count(*pseudopotential));
    }
};

} // namespace paw_one_center
} // namespace q3
