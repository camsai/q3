#pragma once

/**
 * PointwiseOneCenterAtomTerms — one atom's one-center terms for a functional of
 * the density and its gradient.
 *
 * The variant for a PointwiseExchangeCorrelation, an LDA or a GGA: the
 * lm-decomposed one-center densities are summed onto the directions of the
 * angular grid, the functional is evaluated there point by point, and the
 * potential is projected back onto Y_LM (energy.hpp), with D_ij built from
 * those potentials (d_matrix.hpp).
 */

#include <algorithm>
#include <array>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/pointwise.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/result.hpp"
#include "layer_4_computation/paw/one_center/convention/init.hpp"
#include "layer_4_computation/paw/one_center/d_matrix.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"

namespace q3 {
namespace paw_one_center {

/// One-center energies and D for a functional evaluated point by point without τ.
class PointwiseOneCenterAtomTerms : public OneCenterAtomTerms {
  public:
    /// `functional` is borrowed for the lifetime of this object.
    explicit PointwiseOneCenterAtomTerms(const PointwiseExchangeCorrelation& functional)
        : functional_(functional), gradient_corrected_(functional.requires_density_gradient()) {}

    /// The quadrature the density needs, one order finer with the harmonics' gradients for a GGA.
    void prepare_species(SpeciesOneCenterContext& context, int requested_angular_order) override {
        /**
         * The grid must integrate products of harmonics up to the density's
         * own largest L (2·l_max). GGA raises the effective angular order
         * by one because the density gradient couples neighboring angular
         * momenta. Without the increment, a d-channel density received
         * only 15 azimuthal points rather than 18 and its highest gradient
         * modes could alias. The dataset still drives the order unless the
         * caller explicitly asks for more.
         */
        int density_order = 2 * maximum_partial_wave_angular_momentum(*context.pseudopotential);
        int functional_order = density_order + (gradient_corrected_ ? 1 : 0);
        context.build_angular_tables(std::max(requested_angular_order, functional_order));
        if (gradient_corrected_) {
            context.build_harmonic_gradients();
        }
    }

    /// Both branches' Hartree and exchange-correlation, and D from their potentials.
    [[nodiscard]] OneCenterAtomResult compute(const SpeciesOneCenterContext& context,
                                              const OnSiteOccupancies& occupancies) const override {
        int number_of_spins = occupancies.number_of_spin_components;
        const auto& paw = *context.pseudopotential;
        const auto* harmonic_gradients = gradients_read(context);

        OneCenterAtomResult result;
        if (number_of_spins == 1) {
            auto densities =
                build_one_center_densities(paw, context.expansion, occupancies, context.gaunt, 0);
            result.energies.push_back(
                compute_one_center_energy_either_mode(paw,
                                                      densities,
                                                      context.angular_grid,
                                                      context.harmonics,
                                                      functional_,
                                                      harmonic_gradients,
                                                      context.convention->options()));
        } else {
            std::vector<OneCenterDensities> densities_by_spin;
            densities_by_spin.reserve(number_of_spins);
            for (int spin = 0; spin < number_of_spins; spin++)
                densities_by_spin.push_back(build_one_center_densities(
                    paw, context.expansion, occupancies, context.gaunt, spin));
            result.energies = compute_one_center_energy_spin(paw,
                                                             densities_by_spin,
                                                             context.angular_grid,
                                                             context.harmonics,
                                                             functional_,
                                                             harmonic_gradients,
                                                             context.convention->options());
        }

        result.d_matrices.reserve(result.energies.size());
        for (const OneCenterEnergy& energy : result.energies)
            result.d_matrices.push_back(
                compute_one_center_d_matrix(paw, context.expansion, context.gaunt, energy));
        return result;
    }

    /// The functional itself, with the harmonics' gradients for a GGA.
    void describe_reference_state(const SpeciesOneCenterContext& context,
                                  ReferenceStateInputs& inputs) const override {
        inputs.functional = &functional_;
        inputs.harmonic_gradients = gradients_read(context);
    }

  private:
    /**
     * The harmonics' gradients the energy routines read, or none for an LDA,
     * which is how those routines choose between their two forms (energy.hpp).
     */
    [[nodiscard]] const std::vector<std::vector<std::array<Real, 3>>>*
    gradients_read(const SpeciesOneCenterContext& context) const {
        return gradient_corrected_ ? &context.harmonic_gradients : nullptr;
    }

    const PointwiseExchangeCorrelation& functional_;
    /// Whether the functional reads the density's gradient: a GGA rather than an LDA.
    bool gradient_corrected_;
};

} // namespace paw_one_center
} // namespace q3
