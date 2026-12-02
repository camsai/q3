#pragma once

/**
 * OnnxTensorProgram — a MachineLearnedTensorProgram run by ONNX Runtime.
 *
 * Loads an ONNX graph and evaluates it on the CPU. Inputs are matched to the
 * graph's declared input names; every output is returned under its declared
 * name. ONNX Runtime does not differentiate, so a model used as a functional
 * exports its gradients as outputs (GradientExportedEnergyModel).
 *
 * Only this class's .cpp includes ONNX Runtime; the header is plain C++, so
 * anything may include it in a build without the library. It is compiled when
 * Q3 is configured with -DQ3_WITH_ONNXRUNTIME=ON.
 *
 * Two things ONNX makes easy to get wrong are refused here rather than later:
 * an output that is not double precision (exporters narrow silently), and an
 * input the graph declares that the feature builder did not supply.
 */

#include <memory>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_contents.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/tensor_program/init.hpp"

namespace q3 {

/// An ONNX graph evaluated by ONNX Runtime.
class OnnxTensorProgram : public MachineLearnedTensorProgram {
  public:
    /// Load the ONNX graph in `contents`.
    explicit OnnxTensorProgram(const MachineLearnedModelContents& contents);
    ~OnnxTensorProgram() override;

    /// Evaluate the graph on `inputs`; every output must be double precision.
    [[nodiscard]] NamedTensorSet run(const NamedTensorSet& inputs) const override;

  private:
    struct Session;
    std::unique_ptr<Session> session_;
};

} // namespace q3
