#pragma once

/**
 * ConvergedSilicon — a converged SCF of two-atom FCC silicon that tests can
 * take orbitals, densities and energies from.
 *
 * Norm-conserving and without a core correction, so the density
 * exchange-correlation sees is the valence one; small enough to converge in a
 * fraction of a second. The object owns everything the iterator borrows, so the
 * iterator stays valid for as long as the object lives.
 *
 * A test that runs the SCF another way -- on the host stand-ins for a device,
 * say -- passes `before_run`, which is handed the iterator after it is built
 * and before it runs; whatever it installs must outlive this object.
 */

#include <gtest/gtest.h>

#include <functional>
#include <memory>
#include <string>

#include "io/pseudopotential/upf_reader.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_1_structure/reciprocal_space/kpoints_grid.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"
#include "layer_4_computation/iterator/kohn_sham/factory.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/pseudopotential/init.hpp"

namespace q3::test_support {

/// Silicon converged on a `mesh`³ k-point grid with the named functional.
struct ConvergedSilicon {
    PseudopotentialSet pseudopotentials;
    Crystal crystal_structure;
    KPointsGrid kpoint_grid;
    std::unique_ptr<KohnShamSCFIterator> scf_iterator;

    /**
     * Converge with `functional` to `convergence_threshold`, with
     * `number_of_bands` bands (0: the iterator's own count), after letting
     * `before_run` set up the iterator.
     */
    explicit ConvergedSilicon(
        int mesh,
        const std::string& functional = "pz",
        Real convergence_threshold = 1e-8,
        int number_of_bands = 0,
        const std::function<void(PlanewaveKohnShamSCFIterator&)>& before_run =
            [](PlanewaveKohnShamSCFIterator& /*iterator*/) {}) {
        pseudopotentials.push_back(
            UPFReader::read(std::string(EXAMPLES_DIR) + "/data/pseudopotentials/nc/Si.pz-vbc.UPF"));
        crystal_structure.set_from_lattice_type(2, 10.263048);
        crystal_structure.add_species(
            AtomSpecies{"Si", 28.08, pseudopotentials[0].valence_charge, "Si.pz-vbc.UPF"});
        crystal_structure.add_atom({0, {0.0, 0.0, 0.0}});
        crystal_structure.add_atom({0, {0.25, 0.25, 0.25}});
        crystal_structure.compute_derived_quantities();
        kpoint_grid.generate(mesh, mesh, mesh, 0, 0, 0);

        KohnShamSCFIteratorConfig config;
        config.crystal_structure = &crystal_structure;
        config.number_of_spin_components = 1;
        config.kpoint_grid = &kpoint_grid;
        config.pseudopotential_set = &pseudopotentials;
        config.wavefunction_energy_cutoff = 16.0;
        config.number_of_bands = number_of_bands;
        config.convergence_threshold = convergence_threshold;
        config.exchange_correlation_functional = functional;
        scf_iterator = create_kohn_sham_iterator_from_config(config);
        before_run(dynamic_cast<PlanewaveKohnShamSCFIterator&>(*scf_iterator));
        scf_iterator->run();
    }

    /// The iterator as the plane-wave one it is, for its basis and orbitals.
    [[nodiscard]] const PlanewaveKohnShamSCFIterator& planewave() const {
        return dynamic_cast<const PlanewaveKohnShamSCFIterator&>(*scf_iterator);
    }
};

/**
 * The total energy, in Rydberg, of silicon on a `mesh`³ grid converged with
 * `functional` to `convergence_threshold`; a run that does not converge fails the
 * calling test.
 */
inline Real converged_silicon_total_energy(int mesh,
                                           const std::string& functional,
                                           Real convergence_threshold) {
    const ConvergedSilicon silicon(mesh, functional, convergence_threshold);
    EXPECT_TRUE(silicon.scf_iterator->is_converged()) << functional;
    return silicon.scf_iterator->total_energy();
}

} // namespace q3::test_support
