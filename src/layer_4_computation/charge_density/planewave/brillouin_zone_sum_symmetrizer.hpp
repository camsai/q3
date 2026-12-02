#pragma once

/**
 * PlanewaveBrillouinZoneSumSymmetrizer — what turns a field summed over one pool's
 * share of the irreducible k-points into the field of the whole Brillouin zone.
 *
 * A density-like field (ρ, τ) is a weighted sum over k-points of products of
 * orbitals. A run that splits its k-points over pools, and keeps only the
 * symmetry-irreducible ones, builds that sum over its own share of the wedge.
 * Two steps complete it, and every such field takes the same two:
 *
 *   1. sum over the pools          (PlanewaveExecutionPolicy::reduce_charge_density)
 *   2. average over the space group (PlanewaveChargeDensitySymmetrizer::symmetrize)
 *
 * after which the field is the one the whole mesh would have given. The
 * charge density takes them in two separate steps of the self-consistent cycle,
 * with the ultrasoft augmentation between them; a field with nothing to add
 * between them, the kinetic energy density, takes them here in one call.
 *
 * It holds the pool reduction and the symmetrizer by reference, and is valid
 * while the run that owns both lasts.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/charge_density/planewave/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/init.hpp"

namespace q3 {

/// Sums a k-point-accumulated field over the pools and averages it over the space group.
class PlanewaveBrillouinZoneSumSymmetrizer {
  public:
    /// Complete fields of `number_of_spin_components` channels on `planewave_basis`'s grid.
    PlanewaveBrillouinZoneSumSymmetrizer(
        const execution::PlanewaveExecutionPolicy& execution_policy,
        const PlanewaveChargeDensitySymmetrizer& symmetrizer,
        const PlanewaveBasis& planewave_basis,
        int number_of_spin_components)
        : execution_policy_(execution_policy)
        , symmetrizer_(symmetrizer)
        , planewave_basis_(planewave_basis)
        , number_of_spin_components_(number_of_spin_components) {}

    /// Sum `field_by_spin` over the pools, then average it over the space group, in place.
    void sum_over_pools_and_symmetrize(std::vector<std::vector<Real>>& field_by_spin) const {
        execution_policy_.reduce_charge_density(field_by_spin);
        symmetrizer_.symmetrize(planewave_basis_, field_by_spin, number_of_spin_components_);
    }

  private:
    const execution::PlanewaveExecutionPolicy& execution_policy_;
    const PlanewaveChargeDensitySymmetrizer& symmetrizer_;
    const PlanewaveBasis& planewave_basis_;
    int number_of_spin_components_;
};

} // namespace q3
