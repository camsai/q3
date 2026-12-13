#pragma once

/**
 * OneCenterAtomTerms — how one atom's one-center energies and D are computed
 * from its on-site occupancies.
 *
 * The one-center terms evaluate the run's functional on each atom's radial
 * grid, and how that is done depends on what the functional reads there:
 *
 *   PointwiseOneCenterAtomTerms   the density, and its gradient for a GGA
 *                                 (a PointwiseExchangeCorrelation)
 *   MetaGGAOneCenterAtomTerms     the kinetic energy density as well
 *                                 (a PointwiseMetaGGAExchangeCorrelation)
 *
 * Which one a run gets is decided once, by create_one_center_atom_terms(), from
 * the pointwise form the functional hands over; PawOneCenterTerms then
 * calls whichever it was given for every atom at every step, and nothing in it
 * asks what kind of functional the run has.
 *
 * A variant also says what its evaluation needs of a species' angular tables
 * (prepare_species()), since the quadrature and the harmonics' gradients are
 * sized by the functional, and with what a convention that rebuilds its
 * reference state is to evaluate it (describe_reference_state()).
 */

#include "layer_4_computation/paw/one_center/atom_terms/internal/result.hpp"
#include "layer_4_computation/paw/one_center/convention/init.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"

namespace q3 {
namespace paw_one_center {

/// One atom's one-center energies and D corrections, from its occupancies.
class OneCenterAtomTerms {
  public:
    virtual ~OneCenterAtomTerms() = default;

    /**
     * Fill the angular tables of `context` -- the quadrature, the harmonics on
     * it and, where this variant differentiates on the sphere, their gradients
     * -- and keep whatever else of the species this variant reads at every
     * step. `context` already holds the dataset, its channel expansion and its
     * Gaunt table. `requested_angular_order` is the least quadrature order the
     * caller wants; the variant raises it to what its functional needs. Called
     * once per PAW species, when the run starts, from one thread.
     */
    virtual void prepare_species(SpeciesOneCenterContext& context, int requested_angular_order) = 0;

    /**
     * The energies and D corrections of one atom of the species of `context`,
     * with `occupancies` in every spin channel of the run. Reads shared tables
     * and writes nothing, so atoms may be computed on separate threads.
     */
    [[nodiscard]] virtual OneCenterAtomResult
    compute(const SpeciesOneCenterContext& context, const OnSiteOccupancies& occupancies) const = 0;

    /**
     * Fill what of `inputs` depends on the functional: the functional a
     * one-center convention rebuilds the dataset's reference state with, and
     * the harmonics' gradients that evaluation reads, from the tables of
     * `context`. The rest of `inputs` is the caller's. A variant whose
     * functional has no form a convention can evaluate hands over one that
     * refuses when used, so the absolute convention, which evaluates nothing,
     * is unaffected.
     */
    virtual void describe_reference_state(const SpeciesOneCenterContext& context,
                                          ReferenceStateInputs& inputs) const = 0;
};

} // namespace paw_one_center
} // namespace q3
