#pragma once

/**
 * load_paw_dataset() — one of the PAW datasets under examples/, as the PAW
 * dataset type the one-center code reads.
 */

#include <memory>
#include <stdexcept>
#include <string>

#include "layer_3_representation/pseudopotential/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "utils/example_dataset.hpp"

namespace q3 {
namespace test_support {

/// examples/data/pseudopotentials/paw/<element>.upf, refused if that file is not a PAW dataset.
inline std::unique_ptr<PawPseudopotential> load_paw_dataset(const std::string& element) {
    std::unique_ptr<Pseudopotential> pseudopotential =
        load_example_dataset("paw/" + element + ".upf");
    if (dynamic_cast<const PawPseudopotential*>(pseudopotential.get()) == nullptr)
        throw std::runtime_error("The fixture for " + element + " is not a PAW dataset");
    return std::unique_ptr<PawPseudopotential>(
        static_cast<PawPseudopotential*>(pseudopotential.release()));
}

} // namespace test_support
} // namespace q3
