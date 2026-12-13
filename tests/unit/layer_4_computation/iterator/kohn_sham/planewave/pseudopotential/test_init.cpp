/**
 * The pseudopotential iterator as the owner of the Kleinman-Bylander projector
 * sets: who reads the same set, and what is kept when.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "io/pseudopotential/upf_reader.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/pseudopotential/planewave/kleinman_bylander_projector_set.hpp"
#include "layer_3_representation/pseudopotential/planewave/kleinman_bylander_projector_set_store.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/kinetic_test_functionals.hpp"
#include "layer_4_computation/effective_potential/internal/hubbard/hubbard.hpp"
#include "layer_4_computation/iterator/kohn_sham/factory.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/pseudopotential/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/pseudopotential/spin_channel_recording_planewave_diagonalizer.hpp"
#include "layer_4_computation/state/kohn_sham/planewave/norm_conserving/init.hpp"

using namespace q3;

namespace {

/**
 * Reads the norm-conserving silicon pseudopotential `pseudopotential_file_name`
 * into `pseudopotential_set` and builds the two-atom silicon cell that uses it
 * in `crystal_structure`.
 */
void build_two_atom_silicon(const std::string& pseudopotential_file_name,
                            PseudopotentialSet& pseudopotential_set,
                            Crystal& crystal_structure) {
    pseudopotential_set.push_back(UPFReader::read(
        std::string(EXAMPLES_DIR) + "/data/pseudopotentials/nc/" + pseudopotential_file_name));
    crystal_structure.set_from_lattice_type(2, 10.263048);
    AtomSpecies si_species{
        "Si", 28.08, pseudopotential_set[0].valence_charge, pseudopotential_file_name};
    crystal_structure.add_species(si_species);
    crystal_structure.add_atom({0, {0.0, 0.0, 0.0}});
    crystal_structure.add_atom({0, {0.25, 0.25, 0.25}});
    crystal_structure.compute_derived_quantities();
}

/// Two-atom silicon after two SCF iterations on a shifted 2x2x2 mesh.
struct IteratedSilicon {
    PseudopotentialSet pseudopotential_set;
    Crystal crystal_structure;
    KPointsGrid kpoint_grid;
    std::unique_ptr<KohnShamSCFIterator> scf_iterator;
    PlanewavePseudopotentialKohnShamSCFIterator* iterator = nullptr;

    IteratedSilicon() {
        build_two_atom_silicon("Si.pz-vbc.UPF", pseudopotential_set, crystal_structure);
        kpoint_grid.generate(2, 2, 2, 1, 1, 1);

        KohnShamSCFIteratorConfig config;
        config.crystal_structure = &crystal_structure;
        config.number_of_spin_components = 1;
        config.kpoint_grid = &kpoint_grid;
        config.pseudopotential_set = &pseudopotential_set;
        config.wavefunction_energy_cutoff = 16.0;
        config.maximum_iterations = 2;
        scf_iterator = create_kohn_sham_iterator_from_config(config);
        scf_iterator->run();
        iterator = dynamic_cast<PlanewavePseudopotentialKohnShamSCFIterator*>(scf_iterator.get());
    }

    [[nodiscard]] int number_of_kpoints() const {
        return kpoint_grid.number_of_kpoints();
    }
};

} // namespace

TEST(PlanewavePseudopotentialKohnShamSCFIterator, TheSCFLeavesEveryKpointsProjectorSetBuilt) {
    IteratedSilicon silicon;
    ASSERT_NE(silicon.iterator, nullptr);
    KleinmanBylanderProjectorSetStore& store = silicon.iterator->projector_set_store();

    ASSERT_EQ(store.number_of_kpoints(), silicon.number_of_kpoints());
    for (int kpoint_index = 0; kpoint_index < silicon.number_of_kpoints(); ++kpoint_index) {
        EXPECT_TRUE(store.is_built(kpoint_index));
        const KleinmanBylanderProjectorSet& projector_set = store.at(kpoint_index);
        EXPECT_EQ(projector_set.number_of_projectors(), 8);
        EXPECT_EQ(projector_set.number_of_plane_waves(),
                  silicon.iterator->number_of_plane_waves(kpoint_index));
        EXPECT_TRUE(
            projector_set.is_built_from(silicon.kpoint_grid[kpoint_index].coordinates,
                                        silicon.crystal_structure,
                                        silicon.iterator->number_of_plane_waves(kpoint_index)));
    }
}

TEST(PlanewavePseudopotentialKohnShamSCFIterator, TheSCFStateReadsTheIteratorsOwnSets) {
    IteratedSilicon silicon;
    ASSERT_NE(silicon.iterator, nullptr);

    NormConservingPlanewaveKohnShamSCFState scf_state = silicon.iterator->result();

    for (int kpoint_index = 0; kpoint_index < silicon.number_of_kpoints(); ++kpoint_index) {
        EXPECT_EQ(&scf_state.projector_set(kpoint_index),
                  &silicon.iterator->projector_set(kpoint_index));
    }
}

TEST(PlanewavePseudopotentialKohnShamSCFIterator, ReleasingTheWorkspaceFreesTheProjectorSets) {
    IteratedSilicon silicon;
    ASSERT_NE(silicon.iterator, nullptr);
    KleinmanBylanderProjectorSetStore& store = silicon.iterator->projector_set_store();

    silicon.iterator->release_scf_workspace();

    for (int kpoint_index = 0; kpoint_index < silicon.number_of_kpoints(); ++kpoint_index) {
        EXPECT_FALSE(store.is_built(kpoint_index));
    }
}

TEST(PlanewavePseudopotentialKohnShamSCFIterator, AfterTheReleaseTheStateGetsOneSetAtATime) {
    IteratedSilicon silicon;
    ASSERT_NE(silicon.iterator, nullptr);
    ASSERT_GE(silicon.number_of_kpoints(), 2);
    NormConservingPlanewaveKohnShamSCFState scf_state = silicon.iterator->result();
    KleinmanBylanderProjectorSetStore& store = silicon.iterator->projector_set_store();
    silicon.iterator->release_scf_workspace();

    // What forces and stress do: walk the k-points, reading each set while at that k-point.
    const KleinmanBylanderProjectorSet& first = scf_state.projector_set(0);
    EXPECT_TRUE(first.is_built());
    EXPECT_FALSE(first.empty());
    EXPECT_FALSE(store.is_built(1));

    const KleinmanBylanderProjectorSet& second = scf_state.projector_set(1);
    EXPECT_TRUE(second.is_built());
    EXPECT_FALSE(store.is_built(0));
}

TEST(PlanewavePseudopotentialKohnShamSCFIterator, ASetRebuiltAfterTheReleaseHoldsTheSameValues) {
    IteratedSilicon silicon;
    ASSERT_NE(silicon.iterator, nullptr);
    const KleinmanBylanderProjectorSet& projector_set = silicon.iterator->projector_set(1);
    const int number_of_elements =
        projector_set.number_of_projectors() * projector_set.number_of_plane_waves();
    const std::vector<Complex> before(projector_set.host(),
                                      projector_set.host() + number_of_elements);

    silicon.iterator->release_scf_workspace();
    const KleinmanBylanderProjectorSet& rebuilt = silicon.iterator->projector_set(1);

    ASSERT_EQ(rebuilt.number_of_projectors() * rebuilt.number_of_plane_waves(), number_of_elements);
    for (int element = 0; element < number_of_elements; ++element) {
        EXPECT_EQ(rebuilt.host()[element], before[static_cast<std::size_t>(element)]);
    }
}

TEST(PlanewavePseudopotentialKohnShamSCFIterator, AStateNoIteratorProducedMakesItsOwnStore) {
    IteratedSilicon silicon;
    ASSERT_NE(silicon.iterator, nullptr);
    NormConservingPlanewaveKohnShamSCFState scf_state = silicon.iterator->result();

    // As a hand-built state has it: no store to share.
    scf_state.projector_sets.reset();
    const KleinmanBylanderProjectorSet& own_set = scf_state.projector_set(0);

    EXPECT_NE(&own_set, &silicon.iterator->projector_set(0));
    EXPECT_EQ(own_set.number_of_projectors(), 8);
    // One set at a time, as the state's consumers read them.
    (void)scf_state.projector_set(1);
    EXPECT_FALSE(scf_state.projector_sets->is_built(0));
    EXPECT_TRUE(scf_state.projector_sets->is_built(1));
}

namespace {

/**
 * Spin-polarized silicon with a Hubbard U on its 3p shell, on a band path: one
 * non-self-consistent pass through a solver that records what it was assigned.
 * The U gives each spin channel a D matrix of its own, which is how a solve is
 * told to be set up for its channel.
 */
struct SpinPolarizedSiliconBandPath {
    PseudopotentialSet pseudopotential_set;
    Crystal crystal_structure;
    KPointsGrid kpoint_grid;
    std::unique_ptr<KohnShamSCFIterator> scf_iterator;
    const test_support::SpinChannelRecordingPlanewaveDiagonalizer* diagonalizer = nullptr;

    SpinPolarizedSiliconBandPath() {
        build_two_atom_silicon("Si.upf", pseudopotential_set, crystal_structure);
        // Eight k-points in two segments of four: the backward sweep re-solves both edges.
        kpoint_grid.generate(2, 2, 2, 0, 0, 0);

        KohnShamSCFIteratorConfig config;
        config.crystal_structure = &crystal_structure;
        config.number_of_spin_components = 2;
        config.starting_magnetization = {0.5};
        config.kpoint_grid = &kpoint_grid;
        config.pseudopotential_set = &pseudopotential_set;
        config.exchange_correlation_functional = "pbe";
        config.wavefunction_energy_cutoff = 12.0;
        config.maximum_iterations = 1;
        config.calculation = "non_self_consistent_field";
        config.band_path = {
            {"first", {0.0, 0.0, 0.0}}, {"second", {0.5, 0.0, 0.0}}, {"third", {0.5, 0.5, 0.0}}};
        config.band_path_points_per_segment = 4;
        config.hubbard = {HubbardSpecification{"Si", "3P", 0.2}};
        scf_iterator = create_kohn_sham_iterator_from_config(config);

        auto recording =
            std::make_unique<test_support::SpinChannelRecordingPlanewaveDiagonalizer>();
        diagonalizer = recording.get();
        dynamic_cast<PlanewaveKohnShamSCFIterator&>(*scf_iterator)
            .set_diagonalizer(std::move(recording));
        scf_iterator->run();
    }
};

} // namespace

/**
 * A solver keeps what it was last assigned, and the forward pass over the
 * k-points ends in the last spin channel. The backward sweep that re-solves the
 * edges of a band path starts again at the first channel, so it has to assign
 * that channel's D matrix (and its v_τ) again: otherwise the first channel's
 * edges are re-solved with the last channel's Hamiltonian.
 */
TEST(PlanewavePseudopotentialKohnShamSCFIterator, EverySolveIsSetUpForItsOwnSpinChannel) {
    using Solve = test_support::SpinChannelRecordingPlanewaveDiagonalizer::Solve;
    const SpinPolarizedSiliconBandPath silicon;
    const std::vector<Solve>& solves = silicon.diagonalizer->solves();
    const int number_of_kpoints = silicon.kpoint_grid.number_of_kpoints();
    const std::size_t number_of_forward_solves = static_cast<std::size_t>(2 * number_of_kpoints);

    // The forward pass solves each k-point state once, in order; the sweep comes after it.
    ASSERT_GT(solves.size(), number_of_forward_solves);
    for (std::size_t solve = 0; solve < number_of_forward_solves; ++solve) {
        ASSERT_EQ(solves[solve].kpoint_index_state, static_cast<int>(solve));
    }
    const std::vector<Complex>* matrix_of_spin[2] = {
        solves[0].hubbard_d_matrix,
        solves[static_cast<std::size_t>(number_of_kpoints)].hubbard_d_matrix};
    ASSERT_NE(matrix_of_spin[0], nullptr);
    ASSERT_NE(matrix_of_spin[1], nullptr);
    ASSERT_NE(matrix_of_spin[0], matrix_of_spin[1]);

    int backward_solves_by_spin[2] = {0, 0};
    for (std::size_t solve = 0; solve < solves.size(); ++solve) {
        const Solve& record = solves[solve];
        ASSERT_GE(record.spin_index, 0);
        ASSERT_LT(record.spin_index, 2);
        EXPECT_EQ(record.hubbard_d_matrix, matrix_of_spin[record.spin_index])
            << "solve " << solve << " of k-point state " << record.kpoint_index_state
            << " (spin channel " << record.spin_index
            << ") ran with the Hubbard D matrix of the other channel";
        if (solve >= number_of_forward_solves) {
            ++backward_solves_by_spin[record.spin_index];
        }
    }
    // Both channels were swept: the first is the one the forward pass left unprepared.
    EXPECT_GT(backward_solves_by_spin[0], 0);
    EXPECT_GT(backward_solves_by_spin[1], 0);
}

/**
 * Each spin channel has a local potential of its own, and the solver caches the
 * one it was solving with: every change of channel, the one that opens the
 * backward sweep included, comes with an invalidation of that cache.
 */
TEST(PlanewavePseudopotentialKohnShamSCFIterator, EverySpinChannelStartsFromAFreshPotentialCache) {
    using Solve = test_support::SpinChannelRecordingPlanewaveDiagonalizer::Solve;
    const SpinPolarizedSiliconBandPath silicon;
    const std::vector<Solve>& solves = silicon.diagonalizer->solves();

    ASSERT_GT(solves.size(), 1u);
    int number_of_channel_changes = 0;
    for (std::size_t solve = 1; solve < solves.size(); ++solve) {
        if (solves[solve].spin_index == solves[solve - 1].spin_index) {
            continue;
        }
        ++number_of_channel_changes;
        EXPECT_GT(solves[solve].number_of_cache_invalidations,
                  solves[solve - 1].number_of_cache_invalidations)
            << "solve " << solve << " changed to spin channel " << solves[solve].spin_index
            << " with the previous channel's cached potential";
    }
    // Up, down in the forward pass; up, down again in the backward sweep.
    EXPECT_EQ(number_of_channel_changes, 3);
}

namespace {

/**
 * Two-atom silicon with two electrons removed and a Hubbard U of 3 eV on its 3p
 * shell, at Γ alone with fixed occupations, converged. Three bands hold the six
 * electrons, so the highest occupied level is two thirds of a p triplet: only
 * the average over the point group keeps the density and the occupation matrix
 * cubic.
 */
struct ChargedHubbardSiliconAtGamma {
    PseudopotentialSet pseudopotential_set;
    Crystal crystal_structure;
    KPointsGrid kpoint_grid;
    std::unique_ptr<KohnShamSCFIterator> scf_iterator;
    PlanewavePseudopotentialKohnShamSCFIterator* iterator = nullptr;

    ChargedHubbardSiliconAtGamma() {
        build_two_atom_silicon("Si.upf", pseudopotential_set, crystal_structure);
        kpoint_grid.generate(1, 1, 1, 0, 0, 0);

        const Real electron_volts_per_rydberg = 13.605693122994;
        KohnShamSCFIteratorConfig config;
        config.crystal_structure = &crystal_structure;
        config.number_of_spin_components = 1;
        config.kpoint_grid = &kpoint_grid;
        config.pseudopotential_set = &pseudopotential_set;
        config.exchange_correlation_functional = "pbe";
        config.wavefunction_energy_cutoff = 16.0;
        config.number_of_bands = 8;
        config.total_charge = 2.0;
        config.mixing_beta = 0.3;
        config.convergence_threshold = 1.0e-10;
        config.maximum_iterations = 100;
        config.use_deterministic_fft_planning = true;
        config.hubbard = {HubbardSpecification{"Si", "3P", 3.0 / electron_volts_per_rydberg}};
        scf_iterator = create_kohn_sham_iterator_from_config(config);
        scf_iterator->run();
        iterator = dynamic_cast<PlanewavePseudopotentialKohnShamSCFIterator*>(scf_iterator.get());
    }
};

} // namespace

/**
 * The half-sphere basis of a Γ-only run keeps the point group, and its density
 * is symmetrized; the Hubbard occupation matrix has to be symmetrized with it.
 * Left as the three filled bands give it, the matrix is anisotropic, V_U splits
 * the p triplet, and the energy is wrong by 0.026 Ry.
 */
TEST(PlanewavePseudopotentialKohnShamSCFIterator,
     AGammaOnlyRunSymmetrizesTheHubbardOccupationMatrix) {
    const ChargedHubbardSiliconAtGamma silicon;
    ASSERT_NE(silicon.iterator, nullptr);
    ASSERT_TRUE(silicon.scf_iterator->is_converged());

    // Levels 2 to 4 are the p triplet.
    const Matrix<Real> eigenvalues = silicon.iterator->eigenvalues();
    EXPECT_NEAR(eigenvalues(0, 1), eigenvalues(0, 2), 1.0e-6);
    EXPECT_NEAR(eigenvalues(0, 2), eigenvalues(0, 3), 1.0e-6);

    /**
     * Dudarev's D is U(1/2 − n), so it is isotropic exactly when n is: each
     * atom's 3×3 block is a multiple of the identity, and the two atoms, which
     * the group exchanges, have the same one.
     */
    const std::vector<Complex> d_matrix =
        silicon.iterator->result().hubbard_d_matrix_per_spin.at(0);
    const std::size_t number_of_orbitals = 6;
    ASSERT_EQ(d_matrix.size(), number_of_orbitals * number_of_orbitals);
    const Complex isotropic_value = d_matrix[0];
    EXPECT_GT(std::abs(isotropic_value), 1.0e-3);
    for (std::size_t row = 0; row < number_of_orbitals; ++row) {
        for (std::size_t column = 0; column < number_of_orbitals; ++column) {
            const Complex expected = row == column ? isotropic_value : Complex(0.0, 0.0);
            EXPECT_NEAR(
                std::abs(d_matrix[row + column * number_of_orbitals] - expected), 0.0, 1.0e-6)
                << "D(" << row << ", " << column << ")";
        }
    }
}

namespace {

/**
 * The iterator with the pieces of its convergence test a unit test has to
 * reach: the density residual it is about to judge, the report that the
 * orbitals changed, and the verdict.
 */
class ConvergenceExposingIterator : public PlanewavePseudopotentialKohnShamSCFIterator {
  public:
    using PlanewavePseudopotentialKohnShamSCFIterator::PlanewavePseudopotentialKohnShamSCFIterator;

    /// Pretend the density residual of the last iteration was `density_residual`.
    void set_density_residual(Real density_residual) {
        density_residual_ = density_residual;
    }

    /// Report the orbitals as they are once more, as a diagonalization that changed nothing would.
    void report_unchanged_orbitals() {
        orbitals_changed();
    }

    /// The iterator's own verdict on the iteration it just finished.
    [[nodiscard]] bool converged_this_iteration() const {
        return is_iteration_converged();
    }
};

/// Two-atom silicon after `iterations` SCF iterations with `functional`, far from converged.
struct UnconvergedSilicon {
    PseudopotentialSet pseudopotential_set;
    Crystal crystal_structure;
    KPointsGrid kpoint_grid;
    std::unique_ptr<ConvergenceExposingIterator> iterator;

    UnconvergedSilicon(const std::string& functional, int iterations) {
        build_two_atom_silicon("Si.pz-vbc.UPF", pseudopotential_set, crystal_structure);
        kpoint_grid.generate(2, 2, 2, 1, 1, 1);

        KohnShamSCFIteratorConfig config;
        config.crystal_structure = &crystal_structure;
        config.number_of_spin_components = 1;
        config.kpoint_grid = &kpoint_grid;
        config.pseudopotential_set = &pseudopotential_set;
        config.wavefunction_energy_cutoff = 16.0;
        config.maximum_iterations = iterations;
        config.convergence_threshold = 1.0e-9;
        config.exchange_correlation_functional = functional;
        iterator = std::make_unique<ConvergenceExposingIterator>(config);
        iterator->run();
    }
};

} // namespace

/**
 * A functional that reads the kinetic energy density τ is not converged by a
 * small density residual alone: τ is not mixed, v_τ lags it by a
 * diagonalization, and after three iterations τ is still moving. Only once the
 * orbitals are reported unchanged, so that τ is stationary too, does the same
 * density residual mean convergence.
 */
TEST(PlanewavePseudopotentialKohnShamSCFIterator,
     ASmallDensityResidualDoesNotConvergeAMovingKineticEnergyDensity) {
    test_support::register_kinetic_functionals();
    UnconvergedSilicon silicon("pz_plus_coupled_kinetic:0.3", 3);
    ASSERT_FALSE(silicon.iterator->is_converged());

    silicon.iterator->set_density_residual(0.0);
    EXPECT_FALSE(silicon.iterator->converged_this_iteration());

    silicon.iterator->report_unchanged_orbitals();
    EXPECT_TRUE(silicon.iterator->converged_this_iteration());
}

/**
 * A functional that does not read τ has no such term: the density residual
 * decides, as it did before τ existed.
 */
TEST(PlanewavePseudopotentialKohnShamSCFIterator,
     TheDensityResidualAloneConvergesAFunctionalOfTheDensity) {
    UnconvergedSilicon silicon("pz", 3);
    ASSERT_FALSE(silicon.iterator->is_converged());

    silicon.iterator->set_density_residual(0.0);
    EXPECT_TRUE(silicon.iterator->converged_this_iteration());
}
