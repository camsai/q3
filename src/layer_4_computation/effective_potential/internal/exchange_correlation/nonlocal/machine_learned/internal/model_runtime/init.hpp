#pragma once

/**
 * MachineLearnedModelRuntime — what can open a model file of one format.
 *
 * One implementation per format or library: TorchScript through libtorch, ONNX,
 * a vendor's own. It is the only place that library is named, which is what
 * lets a functional, its feature builder and every test of them build and run
 * with no machine-learning library installed.
 *
 * Runtimes are found by name in machine_learned_model_runtime_registry(). An
 * add-on asks for the one its model needs; a build that was not configured with
 * it answers with the names it does have, instead of failing to compile.
 */

#include <memory>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_contents.hpp"

namespace q3 {

/// Loads model files of one format.
class MachineLearnedModelRuntime {
  public:
    virtual ~MachineLearnedModelRuntime() = default;

    /// The model in `contents`, ready to evaluate; the bytes are parsed, the path never reopened.
    [[nodiscard]] virtual std::unique_ptr<MachineLearnedEnergyModel>
    load(const MachineLearnedModelContents& contents) const = 0;
};

} // namespace q3
