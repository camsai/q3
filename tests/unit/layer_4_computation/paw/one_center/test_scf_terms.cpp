/**
 * A3 gates — the seams the PAW SCF iterator rests on.
 *
 * The iterator itself is exercised end to end by running an SCF; what cannot
 * be caught that way is a *silent* error, and there are two candidates, both
 * of which produce a converged calculation with a wrong answer:
 *
 *   1. **Dispatch by type where capability was meant.** A PAW dataset answers
 *      no to `== ultrasoft` and yes to `has_augmentation_charges()`. Every
 *      factory that asked the first question was routing PAW down the
 *      norm-conserving path and dropping its augmentation charges.
 *   2. **Channel-order disagreement.** ρ_ij is consumed directly — no conversion
 *      — so the plane-wave side's expanded projector order and the one-center
 *      module's have to be the same order. If they are not, every occupancy
 *      lands in the wrong element while the matrix stays symmetric and
 *      plausible.
 *
 * Both are stated here as predicates rather than left to the SCF to reveal.
 */

#include "io/pseudopotential/factory.hpp"
#include "io/pseudopotential/upf_reader.hpp"
#include "layer_0_core/execution/serial.hpp"
#include "layer_3_representation/basis/planewave/pseudopotential/internal/projector_mapping_table.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/libxc.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/libxc.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/factory.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/pointwise.hpp"
#include "layer_4_computation/paw/one_center/scf_terms.hpp"
#include "utils/mixed_species_one_center_case.hpp"
#include <gtest/gtest.h>
#include <xc.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace q3;
using namespace q3::paw_one_center;

namespace {

std::unique_ptr<Pseudopotential> load_paw(const std::string& element) {
    return UPFReader::read(std::string(EXAMPLES_DIR) + "/data/pseudopotentials/paw/" + element +
                           ".upf");
}

std::unique_ptr<Pseudopotential> load_ultrasoft() {
    return UPFReader::read(std::string(EXAMPLES_DIR) + "/data/pseudopotentials/us/Si_PBE_USPP.UPF");
}

} // namespace

TEST(PawScfTermsTest, PawAnswersTheAugmentationCapabilityButNotTheUltrasoftType) {
    /**
     * The distinction the factories now turn on. Both halves matter: yes to
     * the capability is what routes PAW to the Q(G) tables and the
     * S-operator; no to the type is what keeps the iterator selection —
     * which checks PAW first — from handing it to the ultrasoft iterator and
     * dropping every one-center term.
     */
    PseudopotentialSet set;
    set.push_back(load_paw("Si"));

    EXPECT_TRUE(set.has_augmentation_charges());
    EXPECT_TRUE(set.has_pseudopotential_type(PseudopotentialType::projector_augmented_wave));
    EXPECT_FALSE(set.has_pseudopotential_type(PseudopotentialType::ultrasoft));

    PseudopotentialSet ultrasoft_set;
    ultrasoft_set.push_back(load_ultrasoft());
    EXPECT_TRUE(ultrasoft_set.has_augmentation_charges());
    EXPECT_FALSE(
        ultrasoft_set.has_pseudopotential_type(PseudopotentialType::projector_augmented_wave));
}

TEST(PawScfTermsTest, ChannelExpansionMatchesTheProjectorMappingTableOrder) {
    /**
     * The load-bearing one. `expand_channels` walks the partial waves;
     * `ProjectorMappingTable` walks the β projectors. They are built from
     * different arrays by different code, and ρ_ij is indexed by the second
     * while the one-center engine indexes by the first.
     *
     * Compared element by element rather than by count: two expansions can
     * agree on length and still pair (l, m) differently, which is exactly the
     * failure that stays invisible.
     */
    for (const auto& element : {"Si", "Cu"}) {
        auto pseudopotential = load_paw(element);
        const auto& paw = dynamic_cast<const PawPseudopotential&>(*pseudopotential);
        ASSERT_TRUE(channel_expansion_matches_projectors(paw)) << element;

        auto expansion = expand_channels(paw);

        // Rebuild the plane-wave side's ordering the way the mapping table does.
        std::vector<int> mapping_radial_channel;
        std::vector<int> mapping_lm_index;
        for (int projector = 0; projector < static_cast<int>(paw.projectors.size()); projector++) {
            int angular_momentum = paw.projectors[projector].angular_momentum;
            for (int magnetic_projection : harmonic_order_sequence(angular_momentum)) {
                mapping_radial_channel.push_back(projector);
                mapping_lm_index.push_back(
                    harmonic_combined_degree_order_index(angular_momentum, magnetic_projection));
            }
        }

        ASSERT_EQ(expansion.size(), static_cast<int>(mapping_lm_index.size())) << element;
        for (int channel = 0; channel < expansion.size(); channel++) {
            EXPECT_EQ(expansion.radial_channel[channel], mapping_radial_channel[channel])
                << element << " channel " << channel;
            EXPECT_EQ(expansion.lm_index[channel], mapping_lm_index[channel])
                << element << " channel " << channel;
        }
    }
}

TEST(PawScfTermsTest, DIsTheDerivativeOfTheOneCenterEnergyThroughTheDriver) {
    /**
     * The A2.5 identity re-asserted at the level the SCF actually calls, not
     * only at the level the one-center module's own gate covers. The driver
     * adds channel bookkeeping, a ρ_ij stride, and a per-species context
     * between the SCF and the engine, and an indexing slip in any of those
     * would break D ≡ ∂E/∂ρ_ij while leaving both quantities individually
     * plausible.
     *
     * Checked by finite differences on a single symmetric occupancy pair,
     * through `update()` — the same call the iterator makes each step.
     */
    Crystal crystal;
    crystal.set_from_lattice_type(2, 10.263048); // FCC silicon
    crystal.add_species(AtomSpecies{"Si", 28.08, 4.0, "Si.upf"});
    crystal.add_atom({0, {0.0, 0.0, 0.0}});
    crystal.compute_derived_quantities();

    PseudopotentialSet set;
    set.push_back(load_paw("Si"));
    XC_LibXC functional{1, 9}; // LDA: Slater exchange + Perdew-Zunger correlation

    PawOneCenterTerms terms;
    terms.build(crystal, set, std::make_unique<PointwiseOneCenterAtomTerms>(functional));
    ASSERT_TRUE(terms.is_active());

    int number_of_channels = terms.number_of_channels(0);
    ASSERT_GT(number_of_channels, 0);

    Matrix<Real> occupancies;
    occupancies.assign(1, number_of_channels * number_of_channels, 0.0);
    for (int channel = 0; channel < number_of_channels; channel++)
        occupancies[0][channel * number_of_channels + channel] = 0.35;

    const int first = 0;
    const int second = number_of_channels - 1;
    const Real step = 1e-5;

    terms.update(crystal, occupancies, number_of_channels);
    Real analytic = terms.d_correction(0)[first * number_of_channels + second];

    auto energy_at = [&](Real offset) {
        Matrix<Real> perturbed = occupancies;
        perturbed[0][first * number_of_channels + second] += offset;
        perturbed[0][second * number_of_channels + first] += offset;
        terms.update(crystal, perturbed, number_of_channels);
        return terms.energy();
    };

    /**
     * The perturbation moves two symmetric elements, so the difference
     * quotient is 2·∂E/∂ρ_ij — the same factor the module's own gate accounts
     * for, restated here so the two cannot silently disagree.
     */
    Real numerical = (energy_at(step) - energy_at(-step)) / (2.0 * step) / 2.0;

    EXPECT_NEAR(analytic, numerical, 1e-6 * std::max(1.0, std::abs(numerical)))
        << "D_ij is not ∂E/∂ρ_ij through the SCF driver";
}

namespace {

/**
 * Two halves of a stand-in for the sum over processes, so that a run on
 * several processes can be replayed inside one.
 *
 * A real sum blocks until every process has contributed, which one process
 * playing each part in turn cannot do. The replay is therefore made in two
 * passes over the simulated processes: in the first, each adds its records to
 * a shared total and is left with only its own; in the second, each is handed
 * the finished total. What the second pass leaves in the terms is what that
 * process would hold after the real sum.
 */
class CollectingProcessExecutionPolicy : public execution::SerialExecutionPolicy {
  public:
    CollectingProcessExecutionPolicy(int process_index,
                                     int number_of_processes,
                                     std::vector<Real>& total)
        : process_index_(process_index), number_of_processes_(number_of_processes), total_(total) {}

    int process_index() const override {
        return process_index_;
    }
    int number_of_processes() const override {
        return number_of_processes_;
    }
    void sum_over_all_processes(Real* data, int number_of_elements) const override {
        total_.resize(static_cast<size_t>(number_of_elements), 0.0);
        for (int index = 0; index < number_of_elements; index++)
            total_[static_cast<size_t>(index)] += data[index];
    }

  private:
    int process_index_;
    int number_of_processes_;
    std::vector<Real>& total_;
};

class DeliveringProcessExecutionPolicy : public execution::SerialExecutionPolicy {
  public:
    DeliveringProcessExecutionPolicy(int process_index,
                                     int number_of_processes,
                                     const std::vector<Real>& total)
        : process_index_(process_index), number_of_processes_(number_of_processes), total_(total) {}

    int process_index() const override {
        return process_index_;
    }
    int number_of_processes() const override {
        return number_of_processes_;
    }
    void sum_over_all_processes(Real* data, int number_of_elements) const override {
        std::copy_n(total_.begin(), number_of_elements, data);
    }

  private:
    int process_index_;
    int number_of_processes_;
    const std::vector<Real>& total_;
};

/// Everything the SCF reads from the terms, for an exact comparison.
struct OneCenterTermsSnapshot {
    Real energy;
    std::array<Real, 4> branches;
    std::vector<std::vector<Real>> d_corrections;

    static OneCenterTermsSnapshot
    of(const PawOneCenterTerms& terms, int number_of_atoms, int number_of_spins) {
        OneCenterTermsSnapshot snapshot;
        snapshot.energy = terms.energy();
        const auto& branches = terms.branch_totals();
        snapshot.branches = {branches.all_electron_hartree,
                             branches.pseudo_hartree,
                             branches.all_electron_xc,
                             branches.pseudo_xc};
        for (int spin = 0; spin < number_of_spins; spin++)
            for (int atom_index = 0; atom_index < number_of_atoms; atom_index++)
                snapshot.d_corrections.push_back(terms.d_correction(atom_index, spin));
        return snapshot;
    }
};

/// Makes the run's atom terms afresh for every PawOneCenterTerms a test builds.
using AtomTermsMaker = std::function<std::unique_ptr<OneCenterAtomTerms>()>;

/**
 * The terms as each of `number_of_processes` simulated processes would hold
 * them, compared bit for bit against the single-process result.
 */
void expect_division_over_processes_changes_nothing(const AtomTermsMaker& make_atom_terms,
                                                    int number_of_spins,
                                                    int number_of_processes) {
    test_support::MixedSpeciesOneCenterCase mixed_case;
    int number_of_atoms = mixed_case.crystal.number_of_atoms();

    PawOneCenterTerms reference_terms;
    reference_terms.build(mixed_case.crystal, mixed_case.pseudopotential_set, make_atom_terms());
    auto occupancies = mixed_case.occupancies_by_spin(reference_terms, number_of_spins);
    auto occupancy_pointers = test_support::MixedSpeciesOneCenterCase::pointers_to(occupancies);
    int row_capacity = mixed_case.row_capacity(reference_terms);
    reference_terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);
    auto reference = OneCenterTermsSnapshot::of(reference_terms, number_of_atoms, number_of_spins);
    ASSERT_NE(reference.energy, 0.0);

    std::vector<Real> total;
    for (int process_index = 0; process_index < number_of_processes; process_index++) {
        CollectingProcessExecutionPolicy policy{process_index, number_of_processes, total};
        PawOneCenterTerms terms;
        terms.distribute_atoms_over(policy);
        terms.build(mixed_case.crystal, mixed_case.pseudopotential_set, make_atom_terms());
        terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);
        /**
         * A process alone holds only its own atoms: with more than one
         * process, no single share can already be the whole.
         */
        if (number_of_processes > 1)
            EXPECT_NE(terms.energy(), reference.energy) << "process " << process_index;
    }

    for (int process_index = 0; process_index < number_of_processes; process_index++) {
        DeliveringProcessExecutionPolicy policy{process_index, number_of_processes, total};
        PawOneCenterTerms terms;
        terms.distribute_atoms_over(policy);
        terms.build(mixed_case.crystal, mixed_case.pseudopotential_set, make_atom_terms());
        terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);
        auto combined = OneCenterTermsSnapshot::of(terms, number_of_atoms, number_of_spins);
        EXPECT_EQ(combined.energy, reference.energy) << "process " << process_index;
        EXPECT_EQ(combined.branches, reference.branches) << "process " << process_index;
        EXPECT_EQ(combined.d_corrections, reference.d_corrections) << "process " << process_index;
    }
}

#ifdef _OPENMP
/// The terms of `functional` with one thread and with several, compared bit for bit.
void expect_thread_count_changes_nothing(const XCFunctional& functional, int number_of_spins) {
    test_support::MixedSpeciesOneCenterCase mixed_case;
    int number_of_atoms = mixed_case.crystal.number_of_atoms();
    PawOneCenterTerms terms;
    terms.build(mixed_case.crystal,
                mixed_case.pseudopotential_set,
                create_one_center_atom_terms(functional));
    auto occupancies = mixed_case.occupancies_by_spin(terms, number_of_spins);
    auto occupancy_pointers = test_support::MixedSpeciesOneCenterCase::pointers_to(occupancies);
    int row_capacity = mixed_case.row_capacity(terms);

    int threads_before = omp_get_max_threads();
    omp_set_num_threads(1);
    terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);
    auto single_threaded = OneCenterTermsSnapshot::of(terms, number_of_atoms, number_of_spins);
    for (int number_of_threads : {2, 5}) {
        omp_set_num_threads(number_of_threads);
        /**
         * Repeated, because a race does not show on every pass: threads have
         * to overlap inside the functional for it to corrupt anything.
         */
        for (int repeat = 0; repeat < 5; repeat++) {
            terms.update_by_spin(mixed_case.crystal, occupancy_pointers, row_capacity);
            auto threaded = OneCenterTermsSnapshot::of(terms, number_of_atoms, number_of_spins);
            EXPECT_EQ(threaded.energy, single_threaded.energy)
                << functional.name() << ", " << number_of_threads << " threads";
            EXPECT_EQ(threaded.branches, single_threaded.branches)
                << functional.name() << ", " << number_of_threads << " threads";
            EXPECT_EQ(threaded.d_corrections, single_threaded.d_corrections)
                << functional.name() << ", " << number_of_threads << " threads";
        }
    }
    omp_set_num_threads(threads_before);
}
#endif

} // namespace

TEST(PawScfTermsTest, DividingTheAtomsOverProcessesLeavesEveryNumberBitIdentical) {
    /**
     * The one-center terms are dealt out atom by atom and put back together
     * by a sum over processes. Energies, branch totals and D must not depend
     * on how many processes shared the atoms -- not to a tolerance, exactly,
     * because the SCF trajectory and the parity tests built on it are held
     * bit for bit across rank counts. Two and three processes split the five
     * atoms unevenly; seven leaves two processes with none.
     */
    XC_LibXC functional{101, 130}; // PBE, so the gradient path runs too
    for (int number_of_processes : {1, 2, 3, 7})
        expect_division_over_processes_changes_nothing(
            [&] { return std::make_unique<PointwiseOneCenterAtomTerms>(functional); },
            1,
            number_of_processes);
}

TEST(PawScfTermsTest, DividingTheAtomsOverProcessesIsExactForTwoSpinChannelsToo) {
    XC_LibXC functional{101, 130, 2};
    for (int number_of_processes : {2, 5})
        expect_division_over_processes_changes_nothing(
            [&] { return std::make_unique<PointwiseOneCenterAtomTerms>(functional); },
            2,
            number_of_processes);
}

TEST(PawScfTermsTest, DividingTheAtomsOverProcessesIsExactForAMetaGGA) {
    /**
     * The meta-GGA terms keep per-species state of their own beside the
     * contexts; three species, dealt out unevenly, in one spin channel and in
     * two.
     */
    for (int number_of_spins : {1, 2}) {
        LibXCMetaGGAExchangeCorrelationFunctional r2scan(
            XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, number_of_spins, "r2scan");
        for (int number_of_processes : {1, 3})
            expect_division_over_processes_changes_nothing(
                [&] { return create_one_center_atom_terms(r2scan); },
                number_of_spins,
                number_of_processes);
    }
}

TEST(PawScfTermsTest, AnAtomOfANarrowerSpeciesKeepsItsOwnStrideInTheSharedRecord) {
    /**
     * Records are as wide as the widest species. A narrower atom's D must
     * come back at its own size and equal to what the same atom gives in a
     * cell where it is the only species, which is where a record read at the
     * wrong stride would show.
     */
    test_support::MixedSpeciesOneCenterCase mixed_case;
    XC_LibXC functional{101, 130};
    PawOneCenterTerms mixed_terms;
    mixed_terms.build(mixed_case.crystal,
                      mixed_case.pseudopotential_set,
                      std::make_unique<PointwiseOneCenterAtomTerms>(functional));
    auto occupancies = mixed_case.occupancies_by_spin(mixed_terms, 1);
    int row_capacity = mixed_case.row_capacity(mixed_terms);
    mixed_terms.update(mixed_case.crystal, occupancies[0], row_capacity);

    constexpr int carbon_species_index = 2;
    constexpr int carbon_atom_index = 2;
    int carbon_channels = mixed_terms.number_of_channels(carbon_species_index);
    ASSERT_LT(carbon_channels, row_capacity);
    ASSERT_EQ(static_cast<int>(mixed_terms.d_correction(carbon_atom_index).size()),
              carbon_channels * carbon_channels);

    Crystal carbon_crystal;
    carbon_crystal.set_from_lattice_type(1, 20.0);
    carbon_crystal.add_species(AtomSpecies{"C", 1.0, 4.0, "C.upf"});
    carbon_crystal.add_atom({0, {0.0, 0.0, 0.0}});
    carbon_crystal.compute_derived_quantities();
    PseudopotentialSet carbon_set;
    carbon_set.push_back(load_paw("C"));
    PawOneCenterTerms carbon_terms;
    carbon_terms.build(
        carbon_crystal, carbon_set, std::make_unique<PointwiseOneCenterAtomTerms>(functional));
    Matrix<Real> carbon_occupancies;
    carbon_occupancies.assign(1, carbon_channels * carbon_channels, 0.0);
    for (int element = 0; element < carbon_channels * carbon_channels; element++)
        carbon_occupancies[0][element] = occupancies[0][carbon_atom_index][element];
    carbon_terms.update(carbon_crystal, carbon_occupancies, carbon_channels);

    EXPECT_EQ(mixed_terms.d_correction(carbon_atom_index), carbon_terms.d_correction(0));
}

TEST(PawScfTermsTest, TheThreadCountLeavesEveryNumberBitIdentical) {
    /**
     * The atom loop is threaded, and the functional every thread evaluates is
     * one shared object. Each atom writes its own record and the totals are
     * added up afterwards in atom order, so one thread and several must give
     * the same bits; a functional that kept its scratch arrays per object
     * instead of per thread would not survive this comparison.
     */
#ifndef _OPENMP
    GTEST_SKIP() << "built without OpenMP: the atom loop has one thread to compare";
#else
    for (int number_of_spins : {1, 2}) {
        // PBE through the pointwise terms, and r2SCAN through the meta-GGA ones.
        XC_LibXC pbe{101, 130, number_of_spins};
        LibXCMetaGGAExchangeCorrelationFunctional r2scan(
            XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, number_of_spins, "r2scan");
        for (const XCFunctional* functional :
             {static_cast<const XCFunctional*>(&pbe), static_cast<const XCFunctional*>(&r2scan)}) {
            expect_thread_count_changes_nothing(*functional, number_of_spins);
        }
    }
#endif
}
