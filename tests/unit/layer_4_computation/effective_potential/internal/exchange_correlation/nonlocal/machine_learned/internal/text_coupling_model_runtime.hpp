#pragma once

/**
 * TextCouplingModelRuntime — a model runtime whose "format" is one line of text:
 * the coupling of a NeighbourCouplingEnergyModel.
 *
 * It lets the factory and asset tests load a model through the runtime registry
 * without libtorch or ONNX Runtime in the build.
 */

#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/registry.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/neighbour_coupling_energy_model.hpp"
#include "utils/temporary_path.hpp"

namespace q3::test_support {

/// Reads the coupling from the file and returns a NeighbourCouplingEnergyModel with it.
class TextCouplingModelRuntime : public MachineLearnedModelRuntime {
  public:
    /// The model the one-line file describes.
    [[nodiscard]] std::unique_ptr<MachineLearnedEnergyModel>
    load(const MachineLearnedModelContents& contents) const override {
        std::istringstream text(contents.bytes());
        double coupling = 0.0;
        text >> coupling;
        return std::make_unique<NeighbourCouplingEnergyModel>(coupling);
    }

    /// Register this runtime as "text_coupling", once per test process.
    static void register_once() {
        if (machine_learned_model_runtime_registry().find("text_coupling") != nullptr) {
            return;
        }
        machine_learned_model_runtime_registry().add(
            std::make_unique<NamedFactory<MachineLearnedModelRuntime>>(
                std::vector<std::string>{"text_coupling"},
                [] { return std::make_unique<TextCouplingModelRuntime>(); }));
    }

    /// A temporary model file holding `contents`.
    [[nodiscard]] static std::string write_model_file(const std::string& contents) {
        const std::string path = make_temporary_path(".model");
        std::ofstream(path) << contents;
        return path;
    }
};

} // namespace q3::test_support
