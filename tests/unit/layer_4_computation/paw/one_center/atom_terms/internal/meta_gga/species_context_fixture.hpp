#pragma once

/**
 * carbon_species_context() — the one-center context of the carbon PAW dataset
 * under examples/, with the angular tables a functional of τ asks for.
 */

#include "layer_0_core/math/spherical/coefficients.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"

namespace q3 {
namespace test_support {

/// The context of `carbon`, which is borrowed: expansion, Gaunt table, quadrature and gradients.
inline paw_one_center::SpeciesOneCenterContext
carbon_species_context(const PawPseudopotential& carbon) {
    paw_one_center::SpeciesOneCenterContext context;
    context.pseudopotential = &carbon;
    context.expansion = paw_one_center::expand_channels(carbon);
    const int maximum_angular_momentum =
        paw_one_center::maximum_partial_wave_angular_momentum(carbon);
    context.gaunt = generate_gaunt_coefficients(maximum_angular_momentum);
    context.build_angular_tables(2 * maximum_angular_momentum + 1);
    context.build_harmonic_gradients();
    return context;
}

} // namespace test_support
} // namespace q3
