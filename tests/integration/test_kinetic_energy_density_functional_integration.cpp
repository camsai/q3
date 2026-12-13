#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "io/input/data.hpp"
#include "io/input/parser/yaml.hpp"
#include "io/output/results.hpp"
#include "io/pseudopotential/upf_reader.hpp"
#include "io/quantum_system/kohn_sham/planewave/checkpoint/q3.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/kinetic_test_functionals.hpp"
#include "layer_4_computation/flavors/factory.hpp"
#include "layer_4_computation/iterator/kohn_sham/factory.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/pseudopotential/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/accumulator.hpp"
#include "layer_4_computation/state/kohn_sham/planewave/norm_conserving/init.hpp"
#include "layer_5_properties/forces/planewave/init.hpp"
#include "utils/converged_silicon.hpp"
#include "utils/temporary_path.hpp"

using namespace q3;
using namespace q3::test_support;

namespace {

/// 2 ∫ τ (1 + coupling ρ) d³r of a converged run: the model's energy per unit strength, in Rydberg.
Real model_energy_per_unit_strength(const ConvergedSilicon& silicon, double coupling) {
    const PlanewaveKohnShamSCFIterator& iterator = silicon.planewave();
    const PlanewaveKineticEnergyDensityAccumulator accumulator(iterator.planewave_basis(),
                                                               silicon.crystal_structure,
                                                               silicon.kpoint_grid,
                                                               iterator.quantum_system());
    const std::vector<Real> kinetic =
        accumulator.accumulate(iterator.quantum_system().number_of_bands(), 1)[0];
    const std::vector<Real>& density = silicon.scf_iterator->charge_density_real();
    Real integral = 0.0;
    for (std::size_t point = 0; point < kinetic.size(); ++point) {
        integral += kinetic[point] * (1.0 + coupling * density[point]);
    }
    return 2.0 * integral * silicon.crystal_structure.cell_volume() /
           static_cast<Real>(kinetic.size());
}

/**
 * Converge Perdew-Zunger plus ±strength of the named model and check the total
 * energy against the Hellmann-Feynman theorem: its slope in the strength, at
 * zero, is the model's energy on the unperturbed ground state, and its
 * curvature is negative because the orbitals relax.
 */
void expect_response_as_theory_says(const std::string& functional, double coupling, int mesh) {
    register_kinetic_functionals();
    const std::string label = functional + ", mesh " + std::to_string(mesh);

    const ConvergedSilicon base(mesh, "pz", 1e-10);
    const Real base_energy = base.scf_iterator->total_energy();
    const Real expected_slope = model_energy_per_unit_strength(base, coupling);

    const ConvergedSilicon zero(mesh, functional + ":0.0", 1e-10);
    EXPECT_TRUE(zero.scf_iterator->is_converged()) << label;
    // The same calculation: λ = 0 adds nothing (at Γ both runs are on the half sphere).
    EXPECT_NEAR(zero.scf_iterator->total_energy(), base_energy, 1e-7) << label;

    const Real strength = 0.004;
    const ConvergedSilicon plus(mesh, functional + ":0.004", 1e-10);
    const ConvergedSilicon minus(mesh, functional + ":-0.004", 1e-10);
    EXPECT_TRUE(plus.scf_iterator->is_converged()) << label;
    EXPECT_TRUE(minus.scf_iterator->is_converged()) << label;
    const Real plus_energy = plus.scf_iterator->total_energy();
    const Real minus_energy = minus.scf_iterator->total_energy();

    EXPECT_GT(expected_slope, 1.0) << label;
    EXPECT_NEAR(
        (plus_energy - minus_energy) / (2.0 * strength), expected_slope, 1e-4 * expected_slope)
        << label;
    EXPECT_LT(plus_energy + minus_energy - 2.0 * base_energy, -1e-6) << label;
}

} // namespace

/**
 * A whole SCF with a functional of the kinetic energy density, on a case with
 * a known answer.
 *
 * E_xc = E_PZ + λ T, with T the orbitals' kinetic energy, has v_τ = λ
 * everywhere, so its Hamiltonian term is λ times the kinetic operator: the SCF
 * solves a system whose kinetic energy is scaled by (1 + λ). Every piece of the
 * meta-GGA machinery is on that path -- τ from the orbitals each iteration, the
 * derivative handed to the Hamiltonian, the term applied in the eigensolver,
 * and ∫ v_τ τ removed from the band energy -- and the Hellmann-Feynman theorem
 * gives the answer: dE/dλ at λ = 0 is the kinetic energy of the plain
 * Perdew-Zunger ground state. Dropping the double-counting term or the factor
 * between Hartree and Rydberg changes that slope at first order.
 */
TEST(KineticEnergyDensityFunctionalIntegration, UniformKineticPotentialOnAMesh) {
    expect_response_as_theory_says("pz_plus_kinetic", 0.0, 2);
}

/// A single k-point at Γ, on the half sphere.
TEST(KineticEnergyDensityFunctionalIntegration, UniformKineticPotentialAtGamma) {
    expect_response_as_theory_says("pz_plus_kinetic", 0.0, 1);
}

/**
 * The same with v_τ following the density. A uniform v_τ commutes with the
 * gradient and cannot tell −½∇·(v_τ∇ψ) from −½v_τ∇²ψ, nor expose an eigensolver
 * that mishandles an operator which is not diagonal in reciprocal space; a
 * position-dependent one does both.
 */
TEST(KineticEnergyDensityFunctionalIntegration, PositionDependentKineticPotentialOnAMesh) {
    expect_response_as_theory_says("pz_plus_coupled_kinetic", 20.0, 2);
}

TEST(KineticEnergyDensityFunctionalIntegration, PositionDependentKineticPotentialAtGamma) {
    expect_response_as_theory_says("pz_plus_coupled_kinetic", 20.0, 1);
}

/**
 * A kinetic potential as strong and as uneven as a real meta-GGA's: v_τ between
 * 1 and about 2.6 across the cell, which more than doubles the kinetic operator
 * in the bonds and leaves it nearly alone elsewhere. The eigensolver has to
 * converge on such a Hamiltonian from the first iteration on.
 *
 * At a single k-point the first step, taken from an estimated τ, lets a level
 * cross the triply degenerate valence top, so two of its three states are
 * filled. Only the density symmetrization brings the run back, which the
 * half-sphere representation has had since 2026-11-21: before it, a
 * functional that reads τ had to run Γ on the whole sphere.
 */
TEST(KineticEnergyDensityFunctionalIntegration, StrongPositionDependentKineticPotentialConverges) {
    register_kinetic_functionals();
    for (int mesh : {2, 1}) {
        const ConvergedSilicon strong(mesh, "pz_plus_coupled_kinetic:1.0", 1e-8);
        EXPECT_TRUE(strong.scf_iterator->is_converged()) << "mesh " << mesh;
        EXPECT_LT(strong.scf_iterator->scf_history().size(), 60u) << "mesh " << mesh;
        EXPECT_TRUE(std::isfinite(strong.scf_iterator->total_energy())) << "mesh " << mesh;
        RecordProperty("total_energy_mesh_" + std::to_string(mesh),
                       std::to_string(strong.scf_iterator->total_energy()));
        RecordProperty("scf_iterations_mesh_" + std::to_string(mesh),
                       std::to_string(strong.scf_iterator->scf_history().size()));
    }
}

namespace {

/// A fresh directory, removed with what it holds when the test leaves it, however it leaves.
class DirectoryRemovedOnExit {
  public:
    explicit DirectoryRemovedOnExit(std::string path) : path_(std::move(path)) {
        std::filesystem::create_directories(path_);
    }
    DirectoryRemovedOnExit(const DirectoryRemovedOnExit&) = delete;
    DirectoryRemovedOnExit& operator=(const DirectoryRemovedOnExit&) = delete;
    ~DirectoryRemovedOnExit() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    [[nodiscard]] const std::string& path() const {
        return path_;
    }

  private:
    std::string path_;
};

/// The eigenvalues the results list at k-point state `state`, in rydberg.
std::vector<double> eigenvalues_at(const generated::Results& results, std::size_t state) {
    return find_record<generated::EigenvaluesAtKpoints>(results)
        ->values.at(state)
        .eigenvalues.at(0)
        .energies;
}

} // namespace

/**
 * A non-self-consistent pass with a functional of τ reproduces its SCF's bands.
 *
 * Part of such a functional's potential is the −½∇·(v_τ∇ψ) term, which the
 * saved V_eff does not hold. The pass used to diagonalize without it, in a
 * Hamiltonian the SCF never converged in, and said nothing. The checkpoint now
 * carries v_τ and the pass applies it, so at a k-point of the SCF's own mesh
 * the pass must give back the SCF's eigenvalues; with v_τ replaced by zero it
 * must not, which shows the comparison can see the term; and a checkpoint
 * without v_τ is refused.
 */
TEST(KineticEnergyDensityFunctionalIntegration,
     NonSelfConsistentPassAppliesTheSavedKineticPotential) {
    register_kinetic_functionals();
    const DirectoryRemovedOnExit directory(make_temporary_path("_kinetic_non_self_consistent"));

    YAMLInputParser parser;
    InputData scf_input =
        parser.parse(std::string(EXAMPLES_DIR) + "/total_energy--semiconductor--silicon/nc.yml");
    scf_input.exchange_correlation_functional = "pz_plus_coupled_kinetic:0.3";
    scf_input.wavefunction_energy_cutoff = 20.0;
    scf_input.charge_density_energy_cutoff = 80.0;
    scf_input.convergence_threshold = 1.0e-12;
    scf_input.use_deterministic_fft_planning = true;
    scf_input.output_directory = directory.path();
    scf_input.prefix = "silicon_kinetic";
    const generated::Results scf = create_flavor("self_consistent_field")->run(scf_input);
    ASSERT_TRUE(scf.runtime_log.converged);

    // The first irreducible point of the shifted 2x2x2 mesh the SCF ran on.
    InputData nscf_input = scf_input;
    nscf_input.calculation = "non_self_consistent_field";
    nscf_input.kpoints_list = {{Vector3D{0.25, 0.25, 0.25}, 1.0}};
    const std::vector<double> scf_bands = eigenvalues_at(scf, 0);
    const std::size_t number_of_occupied_bands = 4;

    const std::vector<double> nscf_bands =
        eigenvalues_at(create_flavor("non_self_consistent_field")->run(nscf_input), 0);
    ASSERT_GE(nscf_bands.size(), number_of_occupied_bands);
    for (std::size_t band = 0; band < number_of_occupied_bands; ++band) {
        EXPECT_NEAR(nscf_bands[band], scf_bands[band], 1.0e-6) << "band " << band + 1;
        RecordProperty("band_" + std::to_string(band + 1) + "_difference",
                       std::to_string(nscf_bands[band] - scf_bands[band]));
    }

    const std::string checkpoint_path =
        directory.path() + "/silicon_kinetic.save/effective-potential.q3cp";
    Q3PlanewaveKohnShamQuantumSystemCheckpoint checkpoint;
    KohnShamQuantumSystemSnapshot snapshot;
    ASSERT_TRUE(checkpoint.load(checkpoint_path, snapshot));
    ASSERT_EQ(snapshot.kinetic_potential_real.size(), 1u) << "the SCF saves v_tau";
    ASSERT_EQ(snapshot.kinetic_energy_density_real.size(), 1u) << "and the tau it came from";

    // The same pass in V_eff alone: the term is large enough for the comparison to see.
    KohnShamQuantumSystemSnapshot without_term = snapshot;
    for (std::vector<Real>& channel : without_term.kinetic_potential_real) {
        channel.assign(channel.size(), 0.0);
    }
    ASSERT_TRUE(checkpoint.save(checkpoint_path, without_term));
    const std::vector<double> bands_without_term =
        eigenvalues_at(create_flavor("non_self_consistent_field")->run(nscf_input), 0);
    Real largest_difference = 0.0;
    for (std::size_t band = 0; band < number_of_occupied_bands; ++band) {
        largest_difference =
            std::max(largest_difference, std::abs(bands_without_term[band] - scf_bands[band]));
    }
    EXPECT_GT(largest_difference, 1.0e-2);
    RecordProperty("largest_difference_without_term", std::to_string(largest_difference));

    // A checkpoint with no v_tau at all -- an older build's -- is refused.
    KohnShamQuantumSystemSnapshot without_fields = snapshot;
    without_fields.kinetic_potential_real.clear();
    without_fields.kinetic_energy_density_real.clear();
    ASSERT_TRUE(checkpoint.save(checkpoint_path, without_fields));
    try {
        create_flavor("non_self_consistent_field")->run(nscf_input);
        FAIL() << "a pass without the SCF's kinetic potential must be refused";
    } catch (const std::runtime_error& refusal) {
        EXPECT_NE(std::string(refusal.what()).find("kinetic potential"), std::string::npos)
            << refusal.what();
    }
}

/**
 * An ultrasoft run cannot build τ -- its augmentation part is made of partial
 * waves, which an ultrasoft dataset does not tabulate -- and a functional that
 * reads it is refused, with that reason, at the first evaluation of the
 * functional: before the first solve.
 */
TEST(KineticEnergyDensityFunctionalIntegration, AnUltrasoftRunRefusesAFunctionalOfTau) {
    register_kinetic_functionals();
    const DirectoryRemovedOnExit directory(make_temporary_path("_kinetic_ultrasoft"));
    YAMLInputParser parser;
    InputData input =
        parser.parse(std::string(EXAMPLES_DIR) + "/total_energy--semiconductor--silicon/us.yml");
    input.exchange_correlation_functional = "pz_plus_kinetic:0.1";
    input.wavefunction_energy_cutoff = 20.0;
    input.charge_density_energy_cutoff = 100.0;
    input.output_directory = directory.path();
    try {
        create_flavor("self_consistent_field")->run(input);
        FAIL() << "an ultrasoft run of a functional of tau must be refused";
    } catch (const std::runtime_error& refusal) {
        EXPECT_NE(std::string(refusal.what()).find("is ultrasoft"), std::string::npos)
            << refusal.what();
        EXPECT_NE(std::string(refusal.what()).find("partial waves"), std::string::npos)
            << refusal.what();
        EXPECT_NE(std::string(refusal.what()).find("PAW or norm-conserving"), std::string::npos)
            << refusal.what();
    }
}

namespace {

/**
 * Two-atom silicon with a dataset that carries a core charge, converged with
 * `functional`, its second atom `displacement` (a fraction of the first lattice
 * vector) further from the diamond site than the 0.02 it already is: off the
 * site, so that the atom feels a force.
 */
struct ConvergedSiliconWithCoreCharge {
    PseudopotentialSet pseudopotentials;
    Crystal crystal_structure;
    KPointsGrid kpoint_grid;
    std::unique_ptr<KohnShamSCFIterator> scf_iterator;

    ConvergedSiliconWithCoreCharge(const std::string& functional, Real displacement) {
        pseudopotentials.push_back(
            UPFReader::read(std::string(EXAMPLES_DIR) + "/data/pseudopotentials/nc/Si.upf"));
        crystal_structure.set_from_lattice_type(2, 10.263048);
        crystal_structure.add_species(
            AtomSpecies{"Si", 28.08, pseudopotentials[0].valence_charge, "Si.upf"});
        crystal_structure.add_atom({0, {0.0, 0.0, 0.0}});
        crystal_structure.add_atom({0, {0.27 + displacement, 0.25, 0.25}});
        crystal_structure.compute_derived_quantities();
        kpoint_grid.generate(2, 2, 2, 0, 0, 0);

        KohnShamSCFIteratorConfig config;
        config.crystal_structure = &crystal_structure;
        config.number_of_spin_components = 1;
        config.kpoint_grid = &kpoint_grid;
        config.pseudopotential_set = &pseudopotentials;
        config.wavefunction_energy_cutoff = 20.0;
        config.convergence_threshold = 1.0e-12;
        config.exchange_correlation_functional = functional;
        scf_iterator = create_kohn_sham_iterator_from_config(config);
        scf_iterator->run();
    }

    /// Where the second atom is, Cartesian in bohr.
    [[nodiscard]] Vector3D moved_atom_position() const {
        return crystal_structure.atomic_positions_bohr()[1];
    }

    /// The total force on the second atom, Rydberg per bohr, with no symmetrization.
    [[nodiscard]] Vector3D force_on_moved_atom() const {
        const NormConservingPlanewaveKohnShamSCFState scf_state =
            dynamic_cast<const PlanewavePseudopotentialKohnShamSCFIterator&>(*scf_iterator)
                .result();
        return ForceCalculator::compute_forces(scf_state, "none", true).first[1];
    }
};

} // namespace

/**
 * With a nonlinear core correction the core charge has a share of τ, the von
 * Weizsäcker W[ρ_valence + ρ_core] − W[ρ_valence], and the force on an atom
 * moves its core charge through the first term only. The total force of a
 * converged run, with a functional of τ, is the derivative of its total energy
 * along the line the atom is moved on; contracted with V_xc, which also holds
 * the slopes of −W[ρ_valence], the core-correction force was not, by
 * 8.5e-3 Ry/bohr here.
 *
 * The functional is the one with a uniform v_τ, whose force agrees with the
 * energy to a few 1e-6 Ry/bohr. With the density coupling
 * (pz_plus_coupled_kinetic) v_τ follows the core charge and the same
 * comparison is left 8e-5 Ry/bohr apart (4.2e-2 before the core-charge
 * potential), which KNOWN-ISSUES.md records as open.
 */
TEST(KineticEnergyDensityFunctionalIntegration, ForceWithACoreChargeIsTheEnergysDerivative) {
    register_kinetic_functionals();
    const std::string functional = "pz_plus_kinetic:0.3";
    const Real step = 0.0005;

    const ConvergedSiliconWithCoreCharge at_rest(functional, 0.0);
    const ConvergedSiliconWithCoreCharge raised(functional, step);
    const ConvergedSiliconWithCoreCharge lowered(functional, -step);
    ASSERT_TRUE(at_rest.scf_iterator->is_converged());
    ASSERT_TRUE(raised.scf_iterator->is_converged());
    ASSERT_TRUE(lowered.scf_iterator->is_converged());

    const Vector3D path = raised.moved_atom_position() - lowered.moved_atom_position();
    const Real path_length = std::sqrt(path.x * path.x + path.y * path.y + path.z * path.z);
    const Real finite_difference_force =
        -(raised.scf_iterator->total_energy() - lowered.scf_iterator->total_energy()) / path_length;
    const Vector3D force = at_rest.force_on_moved_atom();
    const Real force_along_path =
        (force.x * path.x + force.y * path.y + force.z * path.z) / path_length;

    // In mRy/bohr, so that the six decimals recorded resolve the difference.
    RecordProperty("finite_difference_force", std::to_string(finite_difference_force * 1.0e3));
    RecordProperty("force_along_path", std::to_string(force_along_path * 1.0e3));
    ASSERT_GT(std::abs(finite_difference_force), 1.0e-2);
    EXPECT_NEAR(force_along_path, finite_difference_force, 1.0e-5);
}
