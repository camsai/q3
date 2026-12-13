#pragma once

/**
 * load_example_dataset() — one of the pseudopotential datasets under
 * examples/, of whatever kind its file is.
 */

#include <memory>
#include <string>

#include "io/pseudopotential/upf_reader.hpp"
#include "layer_3_representation/pseudopotential/init.hpp"

namespace q3 {
namespace test_support {

/// examples/data/pseudopotentials/<relative_path>, e.g. "nc/Si.upf" or "paw/C.upf".
inline std::unique_ptr<Pseudopotential> load_example_dataset(const std::string& relative_path) {
    return UPFReader::read(std::string(EXAMPLES_DIR) + "/data/pseudopotentials/" + relative_path);
}

} // namespace test_support
} // namespace q3
