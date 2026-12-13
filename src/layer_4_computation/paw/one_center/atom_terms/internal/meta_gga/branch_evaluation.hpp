#pragma once

/**
 * MetaGGAOneCenterBranchEvaluation — one branch of an atom's one-center terms,
 * evaluated with a functional of τ: its energies, and per spin channel the
 * radial functions D_ij is integrated against.
 *
 * Filled block by block (MetaGGAOneCenterBlock::project()) and completed with
 * the Hartree potential. fill() then hands one spin channel over in the form
 * the energy and D routines of energy.hpp and d_matrix.hpp read, so the local
 * and gradient parts of D come from the routines a GGA uses; the τ potential
 * stays here, for the part of D only this variant has.
 */

#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"

namespace q3 {
namespace paw_one_center {

/// One branch: its energies, and its potentials per spin channel, [spin][lm][radial point].
struct MetaGGAOneCenterBranchEvaluation {
    /// Zeros of the right shape, for blocks to project onto.
    MetaGGAOneCenterBranchEvaluation(int number_of_spin_channels, int number_of_lm, int mesh_size) {
        const LmChannels zero_channels(static_cast<std::size_t>(number_of_lm),
                                       std::vector<Real>(static_cast<std::size_t>(mesh_size), 0.0));
        const std::size_t spin_channels = static_cast<std::size_t>(number_of_spin_channels);
        exchange_correlation_potential_lm.assign(spin_channels, zero_channels);
        gradient_radial_weight_lm.assign(spin_channels, zero_channels);
        gradient_angular_weight_lm.assign(spin_channels, zero_channels);
        kinetic_energy_density_potential_lm.assign(spin_channels, zero_channels);
    }

    /// Set potential_lm of every spin channel to `hartree_potential` plus its ∂e/∂ρ_σ.
    void add_hartree_potential(const LmChannels& hartree_potential, int mesh_size) {
        potential_lm.clear();
        potential_lm.reserve(exchange_correlation_potential_lm.size());
        for (const LmChannels& exchange_correlation_potential : exchange_correlation_potential_lm) {
            potential_lm.push_back(
                add_potentials(hartree_potential, exchange_correlation_potential, mesh_size));
        }
    }

    /**
     * Hand spin channel `spin` to `target`, the form the energy and D routines
     * read. The branch's energies are recorded on channel 0 and left at zero
     * on the others, so that a sum over channels counts them once.
     */
    void fill(OneCenterBranch& target, int spin) const {
        target.hartree_energy = spin == 0 ? hartree_energy : 0.0;
        target.xc_energy = spin == 0 ? exchange_correlation_energy : 0.0;
        target.potential_lm = potential_lm[spin];
        target.gradient_radial_weight_lm = gradient_radial_weight_lm[spin];
        target.gradient_angular_weight_lm = gradient_angular_weight_lm[spin];
    }

    Real hartree_energy{0.0};
    Real exchange_correlation_energy{0.0};
    /// v_H plus ∂e/∂ρ_σ projected on Y_lm; set by add_hartree_potential().
    std::vector<LmChannels> potential_lm;
    /// ∂e/∂ρ_σ projected on Y_lm, before the Hartree potential is added.
    std::vector<LmChannels> exchange_correlation_potential_lm;
    /// The by-parts weights of the gradient term, P_lm and Q_lm of energy.hpp.
    std::vector<LmChannels> gradient_radial_weight_lm;
    std::vector<LmChannels> gradient_angular_weight_lm;
    /// T_lm(r) = ∫ dΩ ∂e/∂τ_σ Y_lm.
    std::vector<LmChannels> kinetic_energy_density_potential_lm;
};

} // namespace paw_one_center
} // namespace q3
