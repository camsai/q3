#pragma once

/**
 * A small mixed-species PAW cell with a distinct occupancy matrix on every
 * atom, shared by the tests that compare the one-center terms across ways of
 * dividing the atoms.
 *
 * Three species with different channel counts, so that a record or stride
 * sized for the widest species is exercised on the narrower ones, and five
 * atoms, so that two, three and more-than-five processes each get a different
 * uneven share.
 */

#include "io/pseudopotential/upf_reader.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_0_core/types/matrix.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"
#include "layer_4_computation/paw/one_center/scf_terms.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace q3 {
namespace test_support {

struct MixedSpeciesOneCenterCase {
    Crystal crystal;
    PseudopotentialSet pseudopotential_set;

    MixedSpeciesOneCenterCase() {
        crystal.set_from_lattice_type(1, 20.0);
        const std::vector<std::string> elements = {"Si", "Cu", "C"};
        for (const auto& element : elements) {
            std::string path =
                std::string(EXAMPLES_DIR) + "/data/pseudopotentials/paw/" + element + ".upf";
            crystal.add_species(AtomSpecies{element, 1.0, 4.0, path});
            pseudopotential_set.push_back(UPFReader::read(path));
        }
        crystal.add_atom({0, {0.00, 0.00, 0.00}});
        crystal.add_atom({1, {0.50, 0.00, 0.00}});
        crystal.add_atom({2, {0.00, 0.50, 0.00}});
        crystal.add_atom({0, {0.00, 0.00, 0.50}});
        crystal.add_atom({1, {0.50, 0.50, 0.50}});
        crystal.compute_derived_quantities();
    }

    /// The widest species' channel count: the allocated row width of ρ_ij.
    [[nodiscard]] int row_capacity(const paw_one_center::PawOneCenterTerms& terms) const {
        int capacity = 0;
        for (int species_index = 0; species_index < crystal.number_of_species(); species_index++)
            capacity = std::max(capacity, terms.number_of_channels(species_index));
        return capacity;
    }

    /**
     * Symmetric occupancies that differ from atom to atom and from spin to
     * spin, written at each atom's own stride the way the plane-wave side
     * writes them.
     */
    [[nodiscard]] std::vector<Matrix<Real>>
    occupancies_by_spin(const paw_one_center::PawOneCenterTerms& terms, int number_of_spins) const {
        int capacity = row_capacity(terms);
        std::vector<Matrix<Real>> occupancies(static_cast<size_t>(number_of_spins));
        for (int spin = 0; spin < number_of_spins; spin++) {
            auto& for_spin = occupancies[static_cast<size_t>(spin)];
            for_spin.assign(crystal.number_of_atoms(), capacity * capacity, 0.0);
            for (int atom_index = 0; atom_index < crystal.number_of_atoms(); atom_index++) {
                int channels = terms.number_of_channels(crystal.species_type_index(atom_index));
                Real diagonal = (0.30 + 0.04 * atom_index) / number_of_spins + 0.02 * spin;
                Real coupling = 0.01 + 0.002 * atom_index;
                for (int channel = 0; channel < channels; channel++)
                    for_spin[atom_index][channel * channels + channel] = diagonal;
                for_spin[atom_index][channels - 1] += coupling;
                for_spin[atom_index][(channels - 1) * channels] += coupling;
            }
        }
        return occupancies;
    }

    [[nodiscard]] static std::vector<const Matrix<Real>*>
    pointers_to(const std::vector<Matrix<Real>>& occupancies) {
        std::vector<const Matrix<Real>*> pointers;
        for (const auto& for_spin : occupancies)
            pointers.push_back(&for_spin);
        return pointers;
    }
};

} // namespace test_support
} // namespace q3
