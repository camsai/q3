/**
 * The PAW one-center terms on real MPI processes.
 *
 * Run via: mpirun -np N ./build_mpi/q3_tests_mpi
 *
 * `test_scf_terms.cpp` replays the division of atoms over processes inside one
 * process. This is the same statement made through the MPI policy the SCF
 * uses: every rank computes its share, the records are summed over the world
 * communicator, and each rank must end up holding exactly what it computes
 * when it does all the atoms itself. MPI is initialized by the environment in
 * `test_mpi_execution_policy.cpp`, which is part of the same executable.
 */

#include "layer_0_core/execution/mpi.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/libxc.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/pointwise.hpp"
#include "layer_4_computation/paw/one_center/scf_terms.hpp"
#include "utils/mixed_species_one_center_case.hpp"

#include <gtest/gtest.h>
#include <memory>
#include <vector>

namespace q3 {
namespace {

void expect_ranks_agree_with_one_process(int number_of_spins, bool pooled) {
    test_support::MixedSpeciesOneCenterCase mixed_case;
    XC_LibXC functional{101, 130, number_of_spins};
    int number_of_atoms = mixed_case.crystal.number_of_atoms();

    paw_one_center::PawOneCenterTerms reference_terms;
    reference_terms.build(
        mixed_case.crystal,
        mixed_case.pseudopotential_set,
        std::make_unique<paw_one_center::PointwiseOneCenterAtomTerms>(functional));
    auto occupancies = mixed_case.occupancies_by_spin(reference_terms, number_of_spins);
    auto occupancy_pointers = test_support::MixedSpeciesOneCenterCase::pointers_to(occupancies);
    int row_capacity = mixed_case.row_capacity(reference_terms);
    reference_terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);

    execution::MPIExecutionPolicy policy;
    /**
     * Split into one group per process when asked: the atoms are dealt over
     * the processes of the run, so how those are grouped must not matter.
     */
    if (pooled)
        policy.configure_group_topology(policy.world_size());

    paw_one_center::PawOneCenterTerms distributed_terms;
    distributed_terms.distribute_atoms_over(policy);
    distributed_terms.build(
        mixed_case.crystal,
        mixed_case.pseudopotential_set,
        std::make_unique<paw_one_center::PointwiseOneCenterAtomTerms>(functional));
    distributed_terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);

    EXPECT_EQ(distributed_terms.energy(), reference_terms.energy());
    const auto& distributed_branches = distributed_terms.branch_totals();
    const auto& reference_branches = reference_terms.branch_totals();
    EXPECT_EQ(distributed_branches.all_electron_hartree, reference_branches.all_electron_hartree);
    EXPECT_EQ(distributed_branches.pseudo_hartree, reference_branches.pseudo_hartree);
    EXPECT_EQ(distributed_branches.all_electron_xc, reference_branches.all_electron_xc);
    EXPECT_EQ(distributed_branches.pseudo_xc, reference_branches.pseudo_xc);
    for (int spin = 0; spin < number_of_spins; spin++)
        for (int atom_index = 0; atom_index < number_of_atoms; atom_index++)
            EXPECT_EQ(distributed_terms.d_correction(atom_index, spin),
                      reference_terms.d_correction(atom_index, spin))
                << "atom " << atom_index << " spin " << spin;
}

TEST(PawScfTermsMPITest, EveryRankHoldsTheSingleProcessResultBitForBit) {
    expect_ranks_agree_with_one_process(1, false);
}

TEST(PawScfTermsMPITest, GroupingTheRanksIntoPoolsDoesNotChangeTheDivision) {
    expect_ranks_agree_with_one_process(1, true);
}

TEST(PawScfTermsMPITest, TwoSpinChannelsAgreeBitForBitToo) {
    expect_ranks_agree_with_one_process(2, false);
}

} // namespace
} // namespace q3
