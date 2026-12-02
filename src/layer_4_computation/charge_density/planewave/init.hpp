#pragma once

/**
 * PlanewaveChargeDensitySymmetrizer — averages the reciprocal-space charge density
 * over the crystal's space group.
 *
 * It groups G-vectors into shells related by the symmetry operations, then for each
 * shell replaces every member's density component by the (phase-corrected) average
 * over the orbit. Non-symmorphic operations contribute the fractional-translation
 * phase. The symmetrizer owns only the precomputed symmetry operations and shells;
 * the plane-wave basis and the density are passed in per call.
 *
 * The operations are every one spglib reports. For a supercell that includes the
 * pure translations of the smaller cell it repeats: a 2x2x2 diamond cell has 384
 * operations, 48 rotations times 8 translations. spglib's list is closed under
 * composition, so the average is a projector onto densities invariant under the
 * whole group -- the translations remove every Fourier component the repeated
 * cell cannot carry, and the rotations act exactly as they do in the primitive
 * cell. What matters is that this is the same group the k-point mesh was reduced
 * with (SymmetryAnalyzer::reduce_kpoints_internal reads the same list): a reduced
 * wedge only stands in for the full mesh once the density is averaged over the
 * operations that produced it. Quantum ESPRESSO drops every translation-carrying
 * operation of a supercell because its own operation search is not guaranteed to
 * produce a group; carried over here, that left a 2x2x2 silicon cell averaged
 * over the 12-operation subgroup fixing the origin, which happens to leave a
 * shifted mesh invariant, so the supercell converged to the unsymmetrized-mesh
 * density and sat 1.4e-4 Ry above eight primitive cells (camsai/q3#6).
 *
 * The average is taken in two exact steps, because a supercell's group is mostly
 * translations: 64-atom diamond silicon has 1536 operations, 48 rotations times 32
 * pure translations of the primitive lattice. The pure translations form a normal
 * subgroup T, and every operation is one rotation's representative {R|t_R}
 * followed by an element of T. Averaging over T multiplies rho(G) by
 * (1/|T|) sum_tau exp(2 pi i G.tau), which is exactly 1 or exactly 0, and the
 * rotations map the surviving sublattice onto itself; the full average is
 * therefore that mask followed by the average over the 48 representatives. Doing
 * it that way is the same projector at 1/|T| of the cost: the per-shell map holds
 * 48 entries per G-vector instead of 1536 (2.4 GB per rank at 396,599 G-vectors),
 * and an iteration evaluates 48 phases per shell instead of 1536.
 *
 * A G-vector that every rotation leaves in place is a shell of its own, and
 * for it the average is a multiplication: by the mean of the operations'
 * fractional-translation phases, exp(2 pi i G.t). Those phases form a
 * character of the group, so the mean is exactly 1 or exactly 0. Where it is
 * 0 a screw axis or a glide forbids the component outright -- the systematic
 * absences of crystallography, (0, 0, l) with l odd under the 6_3 screw and
 * c-glides of wurtzite's P6_3mc -- and those components are set to zero rather
 * than averaged. Only a polar point group leaves a G-vector other than 0 in
 * place (inversion, or any rotation turning the axis over, pairs G with -G),
 * and only a translation along that axis makes the phases cancel. A wedge
 * k-point leaves such components nonzero whenever its time-reversal partner
 * lies outside its own star, as it does off wurtzite's k_z = 0 and 1/2 planes,
 * and skipping one-member shells -- as this class did until 2026-10-09 -- let
 * them through: the density lost the screw axis, and the levels it makes
 * degenerate at K, A, L and H came out split by meV (camsai/q3#24).
 *
 * The half-sphere representation of a single Γ point stores one G of each
 * ±G pair. A rotation can carry a stored G to one whose partner is the stored
 * one, and the density there is known all the same: it is real, so
 * ρ(−G) = ρ(G)*. A shell member is therefore reached either directly or
 * through its partner, and the average reads, and writes back, the complex
 * conjugate in the second case. The phase of a non-symmorphic operation
 * belongs to the vector itself, so it is taken from the negated Miller
 * indices. Until 2026-11-21 a half-sphere run skipped the symmetrization
 * altogether, and a single Γ point that filled part of a degenerate level --
 * from the first step of a meta-GGA, whose starting τ is an estimate -- had
 * nothing to restore the symmetry and diverged.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "io/logger.hpp"
#include "layer_0_core/math/tolerances.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/symmetry/symmetry.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"

namespace q3 {

class PlanewaveChargeDensitySymmetrizer {
  public:
    /// Precompute the symmetry operations and G-vector shells for the given cell/basis.
    void build_shells(const Crystal& crystal_structure, const PlanewaveBasis& planewave_basis) {
        symmetry_operations_ = SymmetryAnalyzer::get_symmetry_operations(crystal_structure);
        log::info("     Density symmetrization: {} symmetry operations",
                  symmetry_operations_.size());

        int number_of_symmetry_operations = static_cast<int>(symmetry_operations_.size());

        if (number_of_symmetry_operations <= 1) {
            symmetry_initialized_ = false;
            return;
        }
        choose_coset_representatives();
        const int number_of_averaging_operations = static_cast<int>(averaging_operations_.size());

        int number_of_g_vectors = planewave_basis.number_of_g_vectors();
        const auto& g_vectors = planewave_basis.g_vectors();

        // Build a hash map from Miller indices to G-vector index for fast lookup.

        // Key = (miller_index_1, miller_index_2, miller_index_3) packed into a single int64.
        auto miller_to_key =
            [](int miller_index_1, int miller_index_2, int miller_index_3) -> int64_t {
            constexpr int64_t offset = 1000;
            return (int64_t)(miller_index_1 + offset) * (2 * offset + 1) * (2 * offset + 1) +
                   (int64_t)(miller_index_2 + offset) * (2 * offset + 1) +
                   (int64_t)(miller_index_3 + offset);
        };

        std::unordered_map<int64_t, int> miller_index_map;
        miller_index_map.reserve(number_of_g_vectors);
        for (int g_vector_index = 0; g_vector_index < number_of_g_vectors; g_vector_index++) {
            const auto& miller = g_vectors[g_vector_index].miller;
            miller_index_map[miller_to_key(miller.x, miller.y, miller.z)] = g_vector_index;
        }

        std::vector<bool> assigned(number_of_g_vectors, false);
        symmetry_shells_.clear();
        symmetry_shells_.reserve(number_of_g_vectors);

        for (int g_vector_index = 0; g_vector_index < number_of_g_vectors; g_vector_index++) {
            if (assigned[g_vector_index]) {
                continue;
            }

            SymmetryShell shell;
            const auto& miller = g_vectors[g_vector_index].miller;
            std::array<int, 3> miller_indices = {miller.x, miller.y, miller.z};

            // The orbit under the rotations is the orbit under the whole group: T moves no G.
            for (int operation_index = 0; operation_index < number_of_averaging_operations;
                 operation_index++) {
                std::array<int, 3> rotated =
                    rotate_miller_indices(averaging_operations_[operation_index], miller_indices);
                auto it = miller_index_map.find(miller_to_key(rotated[0], rotated[1], rotated[2]));
                // On the half sphere the rotated vector may be stored as its partner -G.
                if (it == miller_index_map.end()) {
                    it =
                        miller_index_map.find(miller_to_key(-rotated[0], -rotated[1], -rotated[2]));
                }
                if (it == miller_index_map.end()) {
                    continue;
                }
                int rotated_index = it->second;
                if (assigned[rotated_index]) {
                    continue; // already a member: assigned is set on insertion
                }
                shell.g_vector_indices.push_back(rotated_index);
                assigned[rotated_index] = true;
            }

            if (!shell.g_vector_indices.empty()) {
                shell.forbidden_by_pure_translations =
                    is_forbidden_by_pure_translations(miller_indices);
                build_rotated_member_indices(g_vectors, shell);
                symmetry_shells_.push_back(std::move(shell));
            }
        }

        systematically_absent_g_vector_indices_.clear();
        for (const auto& shell : symmetry_shells_) {
            if (shell.g_vector_indices.size() != 1) {
                continue;
            }
            const auto& miller = g_vectors[shell.g_vector_indices[0]].miller;
            if (is_forbidden_by_a_translation({miller.x, miller.y, miller.z})) {
                systematically_absent_g_vector_indices_.push_back(shell.g_vector_indices[0]);
            }
        }

        symmetry_initialized_ = true;
    }

    /// Symmetrize the spin-resolved real-space charge density in place.
    /**
     * Symmetrize charge density given in G-space and produce both symmetrized
     * G-space and R-space outputs with a single G→R FFT.
     *
     * This avoids the R→G FFT that the real-space interface would require,
     * saving ~100ms per call for large grids. The caller provides the G-space
     * density (typically available from construct_density_from_states or
     * add_augmentation), and receives the symmetrized G-space density in-place
     * plus the symmetrized R-space density in the output parameter.
     */
    void symmetrize_from_g_space(const PlanewaveBasis& planewave_basis,
                                 std::vector<std::vector<Complex>>& charge_density_g_components,
                                 std::vector<std::vector<Real>>& charge_density_real,
                                 int number_of_spin_components) const {
        if (!symmetry_initialized_) {
            // No symmetry to apply — just do G→R transform
            for (int spin_index = 0; spin_index < number_of_spin_components; spin_index++) {
                planewave_basis.rho_g_to_r(charge_density_g_components[spin_index],
                                           charge_density_real[spin_index]);
            }
            return;
        }

        const std::vector<bool> is_non_symmorphic = averaging_operation_is_non_symmorphic();

        for (const auto& shell : symmetry_shells_) {
            if (static_cast<int>(shell.g_vector_indices.size()) <= 1 && !shell.reaches_a_partner) {
                continue;
            }
            symmetrize_shell(planewave_basis,
                             number_of_spin_components,
                             shell,
                             is_non_symmorphic,
                             charge_density_g_components);
        }
        zero_systematically_absent_components(number_of_spin_components,
                                              charge_density_g_components);

        // Single G→R transform for each spin component
        for (int spin_index = 0; spin_index < number_of_spin_components; spin_index++) {
            planewave_basis.rho_g_to_r(charge_density_g_components[spin_index],
                                       charge_density_real[spin_index]);
        }
    }

    void symmetrize(const PlanewaveBasis& planewave_basis,
                    std::vector<std::vector<Real>>& charge_density_real,
                    int number_of_spin_components) const {
        if (!symmetry_initialized_) {
            return;
        }

        std::vector<std::vector<Complex>> charge_density_g_components(number_of_spin_components);
        for (int spin_index = 0; spin_index < number_of_spin_components; spin_index++) {
            planewave_basis.rho_r_to_g(charge_density_real[spin_index],
                                       charge_density_g_components[spin_index]);
        }

        const std::vector<bool> is_non_symmorphic = averaging_operation_is_non_symmorphic();

        for (const auto& shell : symmetry_shells_) {
            if (static_cast<int>(shell.g_vector_indices.size()) <= 1 && !shell.reaches_a_partner) {
                continue;
            }
            symmetrize_shell(planewave_basis,
                             number_of_spin_components,
                             shell,
                             is_non_symmorphic,
                             charge_density_g_components);
        }
        zero_systematically_absent_components(number_of_spin_components,
                                              charge_density_g_components);

        for (int spin_index = 0; spin_index < number_of_spin_components; spin_index++) {
            planewave_basis.rho_g_to_r(charge_density_g_components[spin_index],
                                       charge_density_real[spin_index]);
        }
    }

    [[nodiscard]] bool is_initialized() const {
        return symmetry_initialized_;
    }
    [[nodiscard]] int number_of_shells() const {
        return static_cast<int>(symmetry_shells_.size());
    }
    [[nodiscard]] int number_of_symmetry_operations() const {
        return static_cast<int>(symmetry_operations_.size());
    }
    /**
     * Operations the per-shell average runs over: one per rotation, the pure translations
     * having been folded into a mask. Equal to number_of_symmetry_operations() for a
     * primitive cell.
     */
    [[nodiscard]] int number_of_averaging_operations() const {
        return static_cast<int>(averaging_operations_.size());
    }
    /// G-vectors whose component a screw axis or glide forbids; zero unless the group is polar.
    [[nodiscard]] int number_of_systematically_absent_g_vectors() const {
        return static_cast<int>(systematically_absent_g_vector_indices_.size());
    }

  private:
    struct SymmetryShell {
        std::vector<int> g_vector_indices;

        /**
         * Which member of this shell each symmetry operation carries each
         * member to: `rotated_member_indices[member][operation]`, or -1 when
         * the rotated G-vector is not in the basis.
         *
         * Built once with the shell, because it is a function of the Miller
         * indices and the point group and neither moves during an SCF. It
         * used to be rediscovered on every iteration by a linear search over
         * the shell for every (member, operation) pair -- O(N_ops * size^2)
         * per shell, per iteration, to recompute an answer that could not
         * have changed.
         */
        std::vector<std::vector<int>> rotated_member_indices;

        /**
         * Whether the operation carries the member to the *partner* -G of the
         * member rotated_member_indices names, rather than to that member: only
         * on the half sphere, where one of each ±G pair is stored. The density
         * there is the complex conjugate of the stored one. Same shape as
         * rotated_member_indices.
         */
        std::vector<std::vector<std::uint8_t>> rotated_member_is_partner;

        /**
         * Whether any operation reaches a partner. A one-member shell needs no
         * average unless one does: G alone is its own orbit, but G with its
         * partner is an orbit of two vectors stored once.
         */
        bool reaches_a_partner{false};

        /**
         * Whether the average over the pure translations is zero here. It is a property of
         * the shell, not of one member: the rotations map the lattice the translations
         * leave alone onto itself.
         */
        bool forbidden_by_pure_translations{false};
    };
    std::vector<SymmetryOperation> symmetry_operations_;
    /// Index into symmetry_operations_ of each rotation's representative.
    std::vector<int> averaging_operations_;
    /// The fractional translations of the operations whose rotation is the identity.
    std::vector<Vector3D> pure_translations_;
    std::vector<SymmetryShell> symmetry_shells_;
    /// One-member shells whose translation phases cancel; zeroed after every average.
    std::vector<int> systematically_absent_g_vector_indices_;
    bool symmetry_initialized_{false};

    /**
     * Whether the group average of the component at `miller` is zero.
     *
     * The operations that leave G in place multiply its component by
     * exp(2 pi i G.t), and those phases are a character of that subgroup:
     * composing {R|t} with {R'|t'} adds R t' to t, and R^T G = G turns the
     * extra phase into exp(2 pi i G.t'). The mean of a character is 1 when it
     * is trivial and 0 otherwise, so the mean is compared against the midpoint
     * rather than any phase against a tolerance -- spglib reports translations
     * unrounded, and a long supercell's pure translations make phases as small
     * as 1/N of a turn.
     */
    [[nodiscard]] bool is_forbidden_by_a_translation(const std::array<int, 3>& miller) const {
        Complex phase_sum(0.0, 0.0);
        int fixing_operations = 0;
        for (int operation_index = 0;
             operation_index < static_cast<int>(symmetry_operations_.size());
             operation_index++) {
            if (rotate_miller_indices(operation_index, miller) != miller) {
                continue;
            }
            const auto& translation = symmetry_operations_[operation_index].fractional_translation;
            Real argument =
                constants::two_pi *
                (miller[0] * translation.x + miller[1] * translation.y + miller[2] * translation.z);
            phase_sum += Complex(std::cos(argument), std::sin(argument));
            fixing_operations++;
        }
        return fixing_operations > 0 && std::abs(phase_sum) < 0.5 * fixing_operations;
    }

    /**
     * One operation per distinct rotation, and the pure translations.
     *
     * Operations sharing a rotation differ by a pure translation, so they form one coset of T,
     * and any member stands for the coset. If the cosets are not all the size of T the list is
     * not the group this factorization assumes, and every operation is averaged over directly.
     */
    void choose_coset_representatives() {
        averaging_operations_.clear();
        pure_translations_.clear();
        const std::array<std::array<int, 3>, 3> identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        std::vector<std::array<std::array<int, 3>, 3>> rotations;
        std::vector<int> coset_sizes;
        for (int operation_index = 0;
             operation_index < static_cast<int>(symmetry_operations_.size());
             operation_index++) {
            const auto& operation = symmetry_operations_[operation_index];
            if (operation.reciprocal_rotation == identity) {
                pure_translations_.push_back(operation.fractional_translation);
            }
            auto found =
                std::find(rotations.begin(), rotations.end(), operation.reciprocal_rotation);
            if (found == rotations.end()) {
                rotations.push_back(operation.reciprocal_rotation);
                averaging_operations_.push_back(operation_index);
                coset_sizes.push_back(1);
            } else {
                coset_sizes[found - rotations.begin()]++;
            }
        }
        const int translation_count = static_cast<int>(pure_translations_.size());
        const bool factorizes = translation_count >= 1 &&
                                std::all_of(coset_sizes.begin(), coset_sizes.end(), [&](int size) {
                                    return size == translation_count;
                                });
        if (!factorizes) {
            log::warn("     Density symmetrization: the operations do not split into cosets of "
                      "the pure translations; averaging over all {} directly",
                      symmetry_operations_.size());
            averaging_operations_.resize(symmetry_operations_.size());
            std::iota(averaging_operations_.begin(), averaging_operations_.end(), 0);
            pure_translations_.assign(1, Vector3D{0.0, 0.0, 0.0});
        }
    }

    /**
     * Whether the average of exp(2 pi i G.tau) over the pure translations is zero. The phases
     * are a character of T, so the mean is exactly 1 or exactly 0, and it is compared against
     * the midpoint.
     */
    [[nodiscard]] bool is_forbidden_by_pure_translations(const std::array<int, 3>& miller) const {
        Complex phase_sum(0.0, 0.0);
        for (const auto& translation : pure_translations_) {
            Real argument =
                constants::two_pi *
                (miller[0] * translation.x + miller[1] * translation.y + miller[2] * translation.z);
            phase_sum += Complex(std::cos(argument), std::sin(argument));
        }
        return std::abs(phase_sum) < 0.5 * static_cast<Real>(pure_translations_.size());
    }

    [[nodiscard]] std::vector<bool> averaging_operation_is_non_symmorphic() const {
        std::vector<bool> is_non_symmorphic(averaging_operations_.size(), false);
        for (std::size_t index = 0; index < averaging_operations_.size(); index++) {
            const auto& fractional_translation =
                symmetry_operations_[averaging_operations_[index]].fractional_translation;
            is_non_symmorphic[index] = (std::abs(fractional_translation.x) >
                                            math::tolerances::zero_vector_magnitude_threshold ||
                                        std::abs(fractional_translation.y) >
                                            math::tolerances::zero_vector_magnitude_threshold ||
                                        std::abs(fractional_translation.z) >
                                            math::tolerances::zero_vector_magnitude_threshold);
        }
        return is_non_symmorphic;
    }

    void zero_systematically_absent_components(
        int number_of_spin_components,
        std::vector<std::vector<Complex>>& charge_density_g_components) const {
        for (int spin_index = 0; spin_index < number_of_spin_components; spin_index++) {
            for (int g_vector_index : systematically_absent_g_vector_indices_) {
                charge_density_g_components[spin_index][g_vector_index] = Complex(0.0, 0.0);
            }
        }
    }

    std::array<int, 3> rotate_miller_indices(int operation_index,
                                             const std::array<int, 3>& miller) const {
        const auto& reciprocal_rotation = symmetry_operations_[operation_index].reciprocal_rotation;
        return {{reciprocal_rotation[0][0] * miller[0] + reciprocal_rotation[0][1] * miller[1] +
                     reciprocal_rotation[0][2] * miller[2],
                 reciprocal_rotation[1][0] * miller[0] + reciprocal_rotation[1][1] * miller[1] +
                     reciprocal_rotation[1][2] * miller[2],
                 reciprocal_rotation[2][0] * miller[0] + reciprocal_rotation[2][1] * miller[1] +
                     reciprocal_rotation[2][2] * miller[2]}};
    }

    /**
     * Fill one shell's rotation map: for each member and each operation, the
     * index *within this shell* of the member the operation rotates it to.
     *
     * A shell is closed under the group by construction, so a rotated
     * G-vector that is in the basis at all is in this shell -- which is what
     * lets the map be an index into the shell rather than into the basis, and
     * why the search it replaces was over the shell.
     *
     * -1 marks an operation whose rotated vector is not in the basis, the
     * same value the search produced when it found nothing, so the
     * symmetrization reads it unchanged.
     */
    void build_rotated_member_indices(const std::vector<GVector>& g_vectors,
                                      SymmetryShell& shell) const {
        const int shell_size = static_cast<int>(shell.g_vector_indices.size());
        const int number_of_averaging_operations = static_cast<int>(averaging_operations_.size());

        std::vector<std::array<int, 3>> shell_miller_indices(shell_size);
        for (int member_index = 0; member_index < shell_size; member_index++) {
            const auto& miller = g_vectors[shell.g_vector_indices[member_index]].miller;
            shell_miller_indices[member_index] = {miller.x, miller.y, miller.z};
        }

        /**
         * Only members the average starts from need a row: the first member's orbit is the
         * whole shell, so symmetrize_shell marks every member done from it. Rows for the
         * others stay empty unless the basis cuts an orbit (a rotated vector missing), which a
         * sphere never does but a row-per-member map would cost shell_size times the memory.
         */
        shell.rotated_member_indices.assign(shell_size, {});
        shell.rotated_member_is_partner.assign(shell_size, {});
        std::vector<bool> reached(shell_size, false);
        for (int member_index = 0; member_index < shell_size; member_index++) {
            if (reached[member_index]) {
                continue;
            }
            auto& row = shell.rotated_member_indices[member_index];
            auto& partner_row = shell.rotated_member_is_partner[member_index];
            row.assign(number_of_averaging_operations, -1);
            partner_row.assign(number_of_averaging_operations, 0);
            for (int operation_index = 0; operation_index < number_of_averaging_operations;
                 operation_index++) {
                const std::array<int, 3> rotated = rotate_miller_indices(
                    averaging_operations_[operation_index], shell_miller_indices[member_index]);
                const std::array<int, 3> partner = {-rotated[0], -rotated[1], -rotated[2]};
                // The vector itself first: on a whole sphere it is always there.
                for (int candidate_index = 0; candidate_index < shell_size; candidate_index++) {
                    if (rotated == shell_miller_indices[candidate_index]) {
                        row[operation_index] = candidate_index;
                        break;
                    }
                }
                for (int candidate_index = 0;
                     row[operation_index] < 0 && candidate_index < shell_size;
                     candidate_index++) {
                    if (partner == shell_miller_indices[candidate_index]) {
                        row[operation_index] = candidate_index;
                        partner_row[operation_index] = 1;
                    }
                }
                if (row[operation_index] >= 0) {
                    reached[row[operation_index]] = true;
                }
                shell.reaches_a_partner =
                    shell.reaches_a_partner || partner_row[operation_index] != 0;
            }
        }
    }

    void symmetrize_shell(const PlanewaveBasis& planewave_basis,
                          int number_of_spin_components,
                          const SymmetryShell& shell,
                          const std::vector<bool>& is_non_symmorphic,
                          std::vector<std::vector<Complex>>& charge_density_g_components) const {
        const auto& g_vectors = planewave_basis.g_vectors();
        int number_of_averaging_operations = static_cast<int>(averaging_operations_.size());
        int number_of_components = number_of_spin_components;
        int shell_size = static_cast<int>(shell.g_vector_indices.size());

        if (shell.forbidden_by_pure_translations) {
            for (int spin_index = 0; spin_index < number_of_components; spin_index++) {
                for (int g_vector_index : shell.g_vector_indices) {
                    charge_density_g_components[spin_index][g_vector_index] = Complex(0.0, 0.0);
                }
            }
            return;
        }

        std::vector<bool> done(shell_size, false);

        for (int shell_member_index = 0; shell_member_index < shell_size; shell_member_index++) {
            if (done[shell_member_index]) {
                continue;
            }

            std::vector<Complex> averaged_density(number_of_components, Complex(0.0, 0.0));
            const std::vector<int>& rotated_shell_indices =
                shell.rotated_member_indices[shell_member_index];
            const std::vector<std::uint8_t>& reaches_partner =
                shell.rotated_member_is_partner[shell_member_index];

            for (int operation_index = 0; operation_index < number_of_averaging_operations;
                 operation_index++) {
                if (rotated_shell_indices[operation_index] < 0) {
                    continue;
                }

                int source_global_index =
                    shell.g_vector_indices[rotated_shell_indices[operation_index]];
                /**
                 * The partner of a stored vector: its density is the conjugate, its Miller
                 * indices the negation.
                 */
                const Real orientation = reaches_partner[operation_index] != 0 ? -1.0 : 1.0;
                const auto source_density = [&](int spin_index) {
                    const Complex stored =
                        charge_density_g_components[spin_index][source_global_index];
                    return reaches_partner[operation_index] != 0 ? std::conj(stored) : stored;
                };

                if (is_non_symmorphic[operation_index]) {
                    /**
                     * Correct formula: rho_sym(G) = (1/N) sum_op e^{+2pi i G_source.t}
                     * rho(G_source) where G_source = R_op^{-T} G (the reciprocal-space rotation of
                     * G).
                     *
                     * Derivation: the symmetry constraint rho(G) = e^{+2pi i G_source.t}
                     * rho(G_source) gives contribution rho(G_source) * e^{+2pi i G_source.t} =
                     * rho(G) for each op when the density is self-consistent. Phase uses G_source
                     * (not G_target).
                     */
                    const auto& source_miller = g_vectors[source_global_index].miller;
                    const auto& fractional_translation =
                        symmetry_operations_[averaging_operations_[operation_index]]
                            .fractional_translation;
                    Real argument = orientation * constants::two_pi *
                                    (source_miller.x * fractional_translation.x +
                                     source_miller.y * fractional_translation.y +
                                     source_miller.z * fractional_translation.z);
                    Complex phase_factor(std::cos(argument), std::sin(argument));
                    for (int spin_index = 0; spin_index < number_of_components; spin_index++) {
                        averaged_density[spin_index] += source_density(spin_index) * phase_factor;
                    }
                } else {
                    for (int spin_index = 0; spin_index < number_of_components; spin_index++) {
                        averaged_density[spin_index] += source_density(spin_index);
                    }
                }
            }

            for (int spin_index = 0; spin_index < number_of_components; spin_index++) {
                averaged_density[spin_index] /= number_of_averaging_operations;
            }

            for (int operation_index = 0; operation_index < number_of_averaging_operations;
                 operation_index++) {
                if (rotated_shell_indices[operation_index] < 0) {
                    continue;
                }

                int target_global_index =
                    shell.g_vector_indices[rotated_shell_indices[operation_index]];
                const bool target_is_partner = reaches_partner[operation_index] != 0;
                const Real orientation = target_is_partner ? -1.0 : 1.0;
                // Store the value of the vector reached, or of its partner when that is stored.
                const auto store = [&](int spin_index, const Complex& value) {
                    charge_density_g_components[spin_index][target_global_index] =
                        target_is_partner ? std::conj(value) : value;
                };

                if (is_non_symmorphic[operation_index]) {
                    /**
                     * Write-back: rho_sym(G_target) = rho_sym(G_ref) * e^{-2pi i G_target.t_map}
                     * where op_map takes G_ref -> G_target = R_map^{-T} G_ref.
                     */
                    const auto& target_miller = g_vectors[target_global_index].miller;
                    const auto& fractional_translation =
                        symmetry_operations_[averaging_operations_[operation_index]]
                            .fractional_translation;
                    Real argument = orientation * constants::two_pi *
                                    (target_miller.x * fractional_translation.x +
                                     target_miller.y * fractional_translation.y +
                                     target_miller.z * fractional_translation.z);
                    Complex phase_factor(std::cos(argument), -std::sin(argument));
                    for (int spin_index = 0; spin_index < number_of_components; spin_index++) {
                        store(spin_index, averaged_density[spin_index] * phase_factor);
                    }
                } else {
                    for (int spin_index = 0; spin_index < number_of_components; spin_index++) {
                        store(spin_index, averaged_density[spin_index]);
                    }
                }
                done[rotated_shell_indices[operation_index]] = true;
            }
        }
    }
};

} // namespace q3
