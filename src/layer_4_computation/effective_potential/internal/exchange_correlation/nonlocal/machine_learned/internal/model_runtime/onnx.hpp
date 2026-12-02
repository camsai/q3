#pragma once

/**
 * OnnxModelRuntime — loads machine-learned models stored as ONNX graphs.
 *
 * Registered as `onnx` when Q3 is configured with -DQ3_WITH_ONNXRUNTIME=ON. A
 * model it loads is a GradientExportedEnergyModel over an OnnxTensorProgram:
 * the graph returns `energy` and a `<feature>_gradient` for each feature the
 * potential needs, because ONNX Runtime evaluates a graph and does not
 * differentiate it.
 *
 * An ONNX file is a description of a computation, not code, which makes this
 * the runtime to prefer for a model file from someone else.
 */

#include <memory>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/gradient_exported.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_contents.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/tensor_program/onnx.hpp"

namespace q3 {

/// The model runtime for ONNX files.
class OnnxModelRuntime : public MachineLearnedModelRuntime {
  public:
    /// The ONNX graph in `contents`, read as an energy model with exported gradients.
    [[nodiscard]] std::unique_ptr<MachineLearnedEnergyModel>
    load(const MachineLearnedModelContents& contents) const override {
        return std::make_unique<GradientExportedEnergyModel>(
            std::make_unique<OnnxTensorProgram>(contents));
    }
};

} // namespace q3
