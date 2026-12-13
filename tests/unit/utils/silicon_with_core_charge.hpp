#pragma once

/**
 * SiliconWithCoreCharge — two-atom silicon with a norm-conserving dataset that
 * carries a core charge, for the tests of what a nonlinear core correction
 * adds to the forces and the stress.
 */

#include <string>

#include "io/pseudopotential/upf_reader.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/basis/planewave/pseudopotential/init.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"

namespace q3 {
namespace test_support {

/**
 * Two-atom silicon with a dataset that carries a core charge, the second atom
 * `displacement` (a fraction of the first lattice vector) from its diamond
 * site: the cell, the basis and the pseudopotential tables, which hold the
 * core charge of these positions.
 */
struct SiliconWithCoreCharge {
    explicit SiliconWithCoreCharge(Real displacement) {
        pseudopotential_set.push_back(
            UPFReader::read(std::string(EXAMPLES_DIR) + "/data/pseudopotentials/nc/Si.upf"));
        crystal_structure.set_from_lattice_type(2, 10.263048);
        crystal_structure.add_species(
            AtomSpecies{"Si", 28.08, pseudopotential_set[0].valence_charge, "Si.upf"});
        crystal_structure.add_atom({0, {0.0, 0.0, 0.0}});
        crystal_structure.add_atom({0, {0.25 + displacement, 0.25, 0.25}});
        crystal_structure.compute_derived_quantities();
        planewave_basis.generate(execution_policy, crystal_structure, 12.0, 48.0);
        pseudopotential_basis.init(crystal_structure, planewave_basis, pseudopotential_set);
    }

    execution::PlanewaveSerialExecutionPolicy execution_policy;
    PseudopotentialSet pseudopotential_set;
    Crystal crystal_structure;
    PlanewaveBasis planewave_basis;
    NormConservingPlanewaveBasis pseudopotential_basis;
};

} // namespace test_support
} // namespace q3
