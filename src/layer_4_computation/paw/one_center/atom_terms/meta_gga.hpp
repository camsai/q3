#pragma once

/**
 * MetaGGAOneCenterAtomTerms — one atom's one-center terms for a functional
 * that reads the kinetic energy density.
 *
 * The formulation is that of Sun, Marsman, Csonka, Ruzsinszky, Hao, Kim, Kresse
 * & Perdew, Phys. Rev. B 84, 035117 (2011): each branch evaluates the
 * functional on the atom's radial × angular grid with its own density and its
 * own kinetic energy density,
 *
 *     all-electron:  n¹ + n_c,           τ¹ + τ_c
 *     pseudo:        ñ¹ + n̂ + ñ_c,       τ̃¹ + τ̃_c
 *
 * where τ¹ and τ̃¹ come from the on-site occupancies and the partial waves
 * (OneCenterValenceKineticEnergyDensities) and τ_c, τ̃_c are the frozen core's
 * and its pseudized form (PawCoreKineticEnergyDensity). The compensation
 * charge n̂ is in the pseudo density, as in every one-center term here, and has
 * no counterpart in τ. The plane-wave grid carries the same pseudo pair,
 * ñ + n̂ + ñ_c with τ̃ + τ̃_c, which is what makes the pseudo branch cancel it
 * inside the sphere.
 *
 * With E = ∫ e(ρ_σ, ∇ρ_a·∇ρ_b, τ_σ), D_ij = ∂E/∂ρ_ij has three parts, each
 * integrated against that branch's own pair density, the pseudo branch
 * entering negatively:
 *
 *   - ∂e/∂ρ_σ, projected on Y_LM, with the Hartree potential (d_matrix.hpp);
 *   - the gradient part, by parts against the perturbation's own channels,
 *     with the field conjugate to ∇δρ_σ, W_σ = Σ_pairs ∂e/∂(∇ρ_a·∇ρ_b)
 *     (δ_aσ ∇ρ_b + δ_bσ ∇ρ_a) (energy.hpp states the construction);
 *   - the τ part, which is new here: τ is linear in ρ_ij, so
 *
 *         D^τ_ij = ½ ∫ v_τ ∇φ_i · ∇φ_j d³r
 *                = ½ Σ_LM G^LM_ij ∫ dr p^L_ij(r) T_LM(r),
 *
 *     with T_LM(r) = ∫ dΩ v_τ(r, Ω) Y_LM(Ω) and p^L_ij the species' pair
 *     functions (OneCenterKineticEnergyDensityPairFunctions), the same table
 *     the valence τ is built from.
 *
 * Every integral uses the quadrature the energy uses, so D is the derivative of
 * the energy this class returns, to rounding, wherever the functional's own
 * derivatives are those of its energy.
 *
 * The pieces the GGA routines of energy.hpp also build -- the Hartree solve,
 * the true density channels with the core's share, their radial derivatives,
 * the products of two channels' gradients, v_H + v_xc -- come from the same
 * functions (energy.hpp, gradient.hpp). What is this variant's own is the
 * evaluation of the functional with τ and its conjugate field W_σ, built from
 * the pairs the functional states rather than from fixed spin channels, which
 * is what lets one routine serve both spin modes; the GGA routines factor 2v_σ
 * out of their angular sums instead, so the two are summed in a different
 * order and are kept apart rather than made to round alike. The frozen core,
 * which carries no moment, is split equally between the spin channels.
 *
 * The parts are in internal/meta_gga/: what a species keeps and the τ part of
 * D (species_terms.hpp), the radial functions a branch is evaluated from
 * (branch_fields.hpp), one block of radial points with the functional's
 * arrays (block.hpp), and what a branch comes to (branch_evaluation.hpp).
 * This class is their order: prepare the species, evaluate both branches
 * block by block, and assemble D.
 */

#include <algorithm>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/refusing_pointwise.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/internal/pointwise.hpp"
#include "layer_4_computation/kinetic_energy_density/one_center/valence.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/block.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_evaluation.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_fields.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/species_terms.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/result.hpp"
#include "layer_4_computation/paw/one_center/convention/init.hpp"
#include "layer_4_computation/paw/one_center/d_matrix.hpp"
#include "layer_4_computation/paw/one_center/densities.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"
#include "layer_4_computation/paw/one_center/radial_poisson.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"

namespace q3 {
namespace paw_one_center {

/// One-center energies and D for a functional evaluated point by point with τ.
class MetaGGAOneCenterAtomTerms : public OneCenterAtomTerms {
  public:
    /// `functional` is borrowed for the lifetime of this object.
    explicit MetaGGAOneCenterAtomTerms(const PointwiseMetaGGAExchangeCorrelation& functional)
        : functional_(functional)
        , reference_state_functional_(
              "This PAW dataset's one-center convention rebuilds the dataset's atomic reference "
              "state with the run's functional, evaluated from the density and its gradient. "
              "The functional of this run reads the kinetic energy density, which that "
              "reference state is not implemented for: use a dataset in the absolute "
              "convention (a UPF PAW dataset) with it.") {}

    /**
     * The quadrature one order finer than the density's, with the harmonics'
     * gradients, as for a GGA: τ has the density's own LM channels. The
     * species' frozen-core τ, its pair functions and its core densities on the
     * mesh are built here, which is where a dataset that cannot give a core τ
     * is refused, and so is the exchange-correlation energy of the core alone,
     * for a convention that asks for it to be taken out.
     */
    void prepare_species(SpeciesOneCenterContext& context, int requested_angular_order) override {
        const PawPseudopotential& paw = *context.pseudopotential;
        context.build_angular_tables(
            std::max(requested_angular_order, 2 * maximum_partial_wave_angular_momentum(paw) + 1));
        context.build_harmonic_gradients();
        MetaGGAOneCenterSpeciesTerms species(paw);
        species.set_core_exchange_correlation_energy(
            core_exchange_correlation_energy(context, species));
        species_.insert_or_assign(&paw, std::move(species));
    }

    /// Both branches with their τ, and D with its τ part.
    [[nodiscard]] OneCenterAtomResult compute(const SpeciesOneCenterContext& context,
                                              const OnSiteOccupancies& occupancies) const override {
        const int number_of_spin_channels = occupancies.number_of_spin_components;
        if (number_of_spin_channels != functional_.number_of_spin_components()) {
            throw std::logic_error(
                "The one-center terms were given occupancies in " +
                std::to_string(number_of_spin_channels) +
                " spin channel(s), and the functional that reads the kinetic energy density was "
                "built for " +
                std::to_string(functional_.number_of_spin_components()));
        }
        const PawPseudopotential& paw = *context.pseudopotential;
        const MetaGGAOneCenterSpeciesTerms& species = prepared_species(paw);

        std::vector<OneCenterDensities> densities;
        std::vector<OneCenterValenceKineticEnergyDensities> kinetic_energy_densities;
        densities.reserve(static_cast<std::size_t>(number_of_spin_channels));
        kinetic_energy_densities.reserve(static_cast<std::size_t>(number_of_spin_channels));
        for (int spin = 0; spin < number_of_spin_channels; spin++) {
            densities.push_back(build_one_center_densities(
                paw, context.expansion, occupancies, context.gaunt, spin));
            kinetic_energy_densities.emplace_back(
                species.pair_functions(), context.expansion, occupancies, context.gaunt, spin);
        }

        LmChannelsBySpin all_electron_density;
        LmChannelsBySpin pseudo_density;
        LmChannelsBySpin all_electron_kinetic_energy_density;
        LmChannelsBySpin pseudo_kinetic_energy_density;
        for (int spin = 0; spin < number_of_spin_channels; spin++) {
            all_electron_density.push_back(&densities[spin].all_electron);
            pseudo_density.push_back(&densities[spin].pseudo);
            all_electron_kinetic_energy_density.push_back(
                &kinetic_energy_densities[spin].all_electron());
            pseudo_kinetic_energy_density.push_back(&kinetic_energy_densities[spin].pseudo());
        }
        MetaGGAOneCenterBranchEvaluation all_electron =
            evaluate_branch(context,
                            all_electron_density,
                            species.all_electron_core_density(),
                            all_electron_kinetic_energy_density,
                            species.core_kinetic_energy_density().all_electron());
        const MetaGGAOneCenterBranchEvaluation pseudo =
            evaluate_branch(context,
                            pseudo_density,
                            species.pseudo_core_density(),
                            pseudo_kinetic_energy_density,
                            species.core_kinetic_energy_density().pseudized());

        /**
         * Only the energy is corrected, never a potential: E_xc[n_c, τ_c] does
         * not depend on the occupancies, so its part of D is zero (energy.hpp
         * does the same for a functional of the density alone).
         */
        if (context.convention->options().subtract_core_exchange_correlation) {
            all_electron.exchange_correlation_energy -= species.core_exchange_correlation_energy();
        }

        OneCenterAtomResult result;
        result.energies.resize(static_cast<std::size_t>(number_of_spin_channels));
        for (int spin = 0; spin < number_of_spin_channels; spin++) {
            all_electron.fill(result.energies[spin].all_electron, spin);
            pseudo.fill(result.energies[spin].pseudo, spin);
        }
        for (int spin = 0; spin < number_of_spin_channels; spin++) {
            std::vector<Real> d_matrix = compute_one_center_d_matrix(
                paw, context.expansion, context.gaunt, result.energies[spin]);
            species.add_kinetic_energy_density_part(
                d_matrix,
                context,
                all_electron.kinetic_energy_density_potential_lm[spin],
                pseudo.kinetic_energy_density_potential_lm[spin]);
            result.d_matrices.push_back(std::move(d_matrix));
        }
        return result;
    }

    /**
     * One that refuses: a reference state is not implemented for a functional
     * of τ. It reads no harmonics' gradients, so none are handed over, whatever
     * the caller had set.
     */
    void describe_reference_state(const SpeciesOneCenterContext& /*context*/,
                                  ReferenceStateInputs& inputs) const override {
        inputs.functional = &reference_state_functional_;
        inputs.harmonic_gradients = nullptr;
    }

  private:
    /// The species prepared for `paw`; a dataset that was not is a mistake of the caller.
    [[nodiscard]] const MetaGGAOneCenterSpeciesTerms&
    prepared_species(const PawPseudopotential& paw) const {
        const auto found = species_.find(&paw);
        if (found == species_.end()) {
            throw std::logic_error("The one-center terms of " + paw.element +
                                   " were asked for before its species was prepared.");
        }
        return found->second;
    }

    /**
     * E_xc[n_c, τ_c] of the all-electron branch: the core alone, split between
     * the spin channels of the run's functional, with no valence.
     */
    [[nodiscard]] Real
    core_exchange_correlation_energy(const SpeciesOneCenterContext& context,
                                     const MetaGGAOneCenterSpeciesTerms& species) const {
        const PawPseudopotential& paw = *context.pseudopotential;
        const LmChannels no_valence(
            static_cast<std::size_t>(density_lm_count(paw)),
            std::vector<Real>(static_cast<std::size_t>(paw.mesh_size), 0.0));
        const LmChannelsBySpin no_valence_by_spin(
            static_cast<std::size_t>(functional_.number_of_spin_components()), &no_valence);
        return evaluate_branch(context,
                               no_valence_by_spin,
                               species.all_electron_core_density(),
                               no_valence_by_spin,
                               species.core_kinetic_energy_density().all_electron())
            .exchange_correlation_energy;
    }

    /**
     * Hartree and exchange-correlation of one branch.
     *
     * @param density_by_spin                u_lm(r) = r² ρ_lm(r) of each spin channel
     * @param core_density                   spherical ρ_core(r) on the whole radial mesh,
     *                                       which exchange-correlation sees and Hartree does not
     * @param kinetic_energy_density_by_spin r² τ_lm(r) of each spin channel
     * @param core_kinetic_energy_density    spherical τ_core(r) on the whole radial mesh
     */
    [[nodiscard]] MetaGGAOneCenterBranchEvaluation
    evaluate_branch(const SpeciesOneCenterContext& context,
                    const LmChannelsBySpin& density_by_spin,
                    const std::vector<Real>& core_density,
                    const LmChannelsBySpin& kinetic_energy_density_by_spin,
                    const std::vector<Real>& core_kinetic_energy_density) const {
        const PawPseudopotential& paw = *context.pseudopotential;
        const int mesh_size = paw.mesh_size;
        const int number_of_spin_channels = static_cast<int>(density_by_spin.size());
        const int number_of_lm = static_cast<int>(density_by_spin[0]->size());

        MetaGGAOneCenterBranchEvaluation branch(number_of_spin_channels, number_of_lm, mesh_size);
        LmChannels hartree_potential;
        branch.hartree_energy = solve_one_center_hartree(
            paw, sum_over_spin_channels(density_by_spin), hartree_potential);

        const MetaGGAOneCenterBranchFields fields(paw,
                                                  density_by_spin,
                                                  core_density,
                                                  kinetic_energy_density_by_spin,
                                                  core_kinetic_energy_density);

        MetaGGAOneCenterBlock block(context, number_of_spin_channels, number_of_lm);
        const int radial_block_size = MetaGGAOneCenterBlock::radial_block_size;
        std::vector<Real> radial_energy(static_cast<std::size_t>(mesh_size), 0.0);
        for (int block_start = 0; block_start < mesh_size; block_start += radial_block_size) {
            const int block_points = std::min(radial_block_size, mesh_size - block_start);
            block.assemble(context, fields, block_start, block_points);
            block.evaluate(functional_);
            block.project(context, block_start, block_points, radial_energy, branch);
        }

        branch.exchange_correlation_energy = cumulative_integral(
            radial_energy, paw.radial_grid_derivative, mesh_size)[mesh_size - 1];
        branch.add_hartree_potential(hartree_potential, mesh_size);
        return branch;
    }

    const PointwiseMetaGGAExchangeCorrelation& functional_;
    RefusingPointwiseExchangeCorrelation reference_state_functional_;
    /// Per species, keyed by its dataset; filled by prepare_species(), read by compute().
    std::map<const PawPseudopotential*, MetaGGAOneCenterSpeciesTerms> species_;
};

} // namespace paw_one_center
} // namespace q3
