#pragma once

/**
 * MetaGGAOneCenterBranchFields — what one branch of an atom's one-center terms
 * evaluates a functional of τ from, per spin channel.
 *
 * A branch (all-electron or pseudo) hands the functional its true density, the
 * density's gradient and its kinetic energy density on the atom's radial ×
 * angular grid. All three are built from radial functions that do not change
 * while the branch is evaluated, and those are what this holds: the true
 * density channels f_lm = u_lm/r² with the spin channel's share of the
 * spherical core in L = 0, their radial derivatives, the valence r² τ_lm, and
 * the share of the core's τ. The frozen core carries no moment, so it is split
 * equally between the spin channels.
 */

#include <cstddef>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/gradient.hpp"

namespace q3 {
namespace paw_one_center {

/// The radial functions one branch's ρ_σ, ∇ρ_σ and τ_σ are summed from.
struct MetaGGAOneCenterBranchFields {
    /**
     * @param density_by_spin                u_lm(r) = r² ρ_lm(r) of each spin channel
     * @param core_density                   spherical ρ_core(r) on the whole radial mesh
     * @param kinetic_energy_density_by_spin r² τ_lm(r) of each spin channel, borrowed for
     *                                       the lifetime of this object
     * @param core_kinetic_energy_density    spherical τ_core(r) on the whole radial mesh
     */
    MetaGGAOneCenterBranchFields(const PawPseudopotential& paw,
                                 const LmChannelsBySpin& density_by_spin,
                                 const std::vector<Real>& core_density,
                                 const LmChannelsBySpin& kinetic_energy_density_by_spin,
                                 const std::vector<Real>& core_kinetic_energy_density)
        : valence_kinetic_energy_density(kinetic_energy_density_by_spin) {
        const int mesh_size = paw.mesh_size;
        const std::size_t spin_channels = density_by_spin.size();
        const Real core_share = 1.0 / static_cast<Real>(spin_channels);

        for (std::size_t spin = 0; spin < spin_channels; spin++) {
            LmChannels values =
                true_density_channels(*density_by_spin[spin], paw.radial_grid, mesh_size);
            add_spherical_core_share(values, core_density, core_share, mesh_size);
            channel_derivatives.push_back(
                radial_derivatives_of_channels(values, paw.radial_grid_derivative, mesh_size));
            channel_values.push_back(std::move(values));
        }
        core_kinetic_energy_density_share.resize(static_cast<std::size_t>(mesh_size));
        for (int point = 0; point < mesh_size; point++) {
            core_kinetic_energy_density_share[point] =
                core_share * core_kinetic_energy_density[point];
        }
    }

    /// f_lm of the true density, the core's share included, [spin][lm][radial point].
    std::vector<LmChannels> channel_values;
    /// df_lm/dr of the same channels.
    std::vector<LmChannels> channel_derivatives;
    /// r² τ_lm of the valence, borrowed.
    LmChannelsBySpin valence_kinetic_energy_density;
    /// Each spin channel's share of the core's τ, [radial point].
    std::vector<Real> core_kinetic_energy_density_share;
};

} // namespace paw_one_center
} // namespace q3
