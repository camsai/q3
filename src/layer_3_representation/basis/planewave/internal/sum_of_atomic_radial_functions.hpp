#pragma once

/**
 * sum_of_atomic_radial_functions() — a radial function per species, put at
 * every atom of that species, on the density G-vectors.
 *
 * The core charge, and the pseudized core τ of PAW atoms, are both such sums:
 *
 *     f(G) = Σ_a f_{s(a)}(|G|) e^{−iG·R_a} / Ω ,
 *
 * with f_s(q) the species' radial function in reciprocal space. Each rank
 * fills its own density G-vectors and one reduction completes the sum over
 * the pool. Each entry is computed from its own G-vector and written to its
 * own slot, so sharing the entries out over threads changes no bit.
 */

#include <complex>
#include <cstddef>
#include <vector>

#include "layer_0_core/execution/threading.hpp"
#include "layer_0_core/math/phase_factor.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

/**
 * f(G) at every density G-vector, by global index, for the atoms of
 * `crystal_structure` on the density grid of `planewave_basis`.
 * `radial_transform(species_index, q)` is f_s(q) for each of the
 * `number_of_species` species, with q = |G| in bohr⁻¹; a species whose transform
 * is exactly zero at a G-vector adds nothing there and is skipped.
 */
template <typename RadialTransform>
[[nodiscard]] std::vector<Complex>
sum_of_atomic_radial_functions(const Crystal& crystal_structure,
                               const PlanewaveBasis& planewave_basis,
                               int number_of_species,
                               const RadialTransform& radial_transform) {
    const std::vector<Real>& g_vector_magnitudes = planewave_basis.g_vector_magnitudes();
    const int number_of_g_vectors = static_cast<int>(g_vector_magnitudes.size());
    const Real cell_volume = crystal_structure.cell_volume();
    std::vector<Complex> sum(static_cast<std::size_t>(number_of_g_vectors), Complex(0.0, 0.0));
    const int number_of_atoms = crystal_structure.number_of_atoms();
    std::vector<Vector3D> atomic_positions(static_cast<std::size_t>(number_of_atoms));
    for (int atom_index = 0; atom_index < number_of_atoms; atom_index++) {
        atomic_positions[atom_index] =
            crystal_structure.convert_from_crystal_to_cartesian(atom_index);
    }
    const LocalDensityGLayout& layout = planewave_basis.local_density_g_layout();
    const int entry_threads = execution::threading::thread_count_for(layout.size(), 512);
#pragma omp parallel for schedule(static) num_threads(entry_threads) if (entry_threads > 1)
    for (int entry = 0; entry < layout.size(); entry++) {
        const int g_vector_index = layout.global_g_indices()[entry];
        const auto& g_vector = planewave_basis.g_vectors()[g_vector_index];
        const Real q_value = g_vector_magnitudes[g_vector_index];
        for (int species_index = 0; species_index < number_of_species; species_index++) {
            const Real transform = radial_transform(species_index, q_value);
            if (transform == 0.0)
                continue;
            Complex structure_factor(0.0, 0.0);
            for (int atom_index = 0; atom_index < number_of_atoms; atom_index++) {
                if (crystal_structure.species_type_index(atom_index) == species_index) {
                    const Real phase =
                        constants::two_pi * g_vector.g_cart.dot(atomic_positions[atom_index]);
                    structure_factor += compute_phase_factor(phase);
                }
            }
            sum[g_vector_index] += transform * structure_factor / cell_volume;
        }
    }
    planewave_basis.fft_rho().reduce_g_space(sum.data(), number_of_g_vectors);
    return sum;
}

} // namespace q3
